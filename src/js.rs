//! JavaScript formulas: `js(a = /path, b = /other/path) { ...body... }`.
//!
//! Each parameter binds a name to a document pointer; the body is the body
//! of a JavaScript function taking those parameters, and its return value
//! becomes the formula's value. The parameter pointers are the formula's
//! dependencies, so re-evaluation and cycle detection never look at the
//! body text — exactly like the scope pointer of `jq(...)`.
//!
//! Evaluation runs in [Boa], a pure-Rust engine, on a dedicated thread:
//!
//! - **Isolation**: every evaluation gets a brand-new engine context, so a
//!   body can never observe or influence another evaluation (no shared
//!   globals, no leftover prototype patches). There is no host access: no
//!   I/O, timers, modules, `eval`/`Function`, and no source of randomness
//!   or wall-clock time (`Math.random` is removed, the clock reads the Unix
//!   epoch, the local time zone is UTC). A result is therefore a function of
//!   the body and its inputs.
//! - **Budgets**: a per-evaluation instruction budget and a recursion limit
//!   stop runaway loops deterministically; a wall-clock limit is the
//!   backstop for work the instruction counter cannot see (engine built-ins
//!   such as a catastrophic regular expression). Every failure becomes an
//!   `Err` that the caller stores as a self-healing `#ERR: js: ...` value.
//! - **Dedicated big-stack thread**: Boa's parser and compiler recurse on
//!   the native stack with no depth limit, so the source-size caps below
//!   are sized against this thread's stack, not the caller's.
//!
//! This contains mistakes, not attackers: engine built-ins can still
//! allocate without bound or recurse natively over a structure built at
//! run time. Treat the right to write formulas as trusted (it is the
//! `formula` permission when auth is on).
//!
//! [Boa]: https://boajs.dev

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use boa_engine::context::time::JsInstant;
use boa_engine::context::{Clock, HostHooks};
use boa_engine::error::{EngineError, RuntimeLimitError};
use boa_engine::realm::Realm;
use boa_engine::{Context, JsError, JsNativeError, JsResult, JsString, JsValue, Source};
use serde_json::Value;

use crate::model::Pointer;

/// Bytecode instructions one evaluation may execute.
pub const INSTRUCTION_BUDGET: usize = 1_000_000;
/// Nested JavaScript calls one evaluation may make.
pub const RECURSION_LIMIT: usize = 256;
/// Wall-clock backstop for one evaluation.
pub const TIME_LIMIT: Duration = Duration::from_secs(5);
/// Largest function body accepted, in bytes.
pub const MAX_BODY_BYTES: usize = 8 * 1024;
/// Most `(`, `[` and `{` characters a body may contain. Together with
/// `MAX_BODY_BYTES` this bounds how deeply the source can nest, and so how
/// much native stack parsing and compiling it can take.
pub const MAX_BODY_BRACKETS: usize = 1024;
/// Largest result accepted, as serialized JSON bytes.
pub const MAX_RESULT_BYTES: usize = 4 * 1024 * 1024;
/// Largest `ArrayBuffer` a body may allocate.
const MAX_BUFFER_BYTES: u64 = 16 * 1024 * 1024;
/// Evaluation threads allowed to exist at once: the active one plus those
/// abandoned by the time limit and still finishing.
const MAX_WORKERS: usize = 4;
/// Stack of the evaluation thread, reserved lazily by the OS. Sized from
/// measurements of Boa 0.22 at the two body caps: about 46 MiB optimized
/// and 350 MiB unoptimized in the worst case.
const STACK_BYTES: usize = if cfg!(debug_assertions) {
    512 << 20
} else {
    128 << 20
};

/// A parsed `js(...) { ... }` formula.
#[derive(Debug)]
pub struct JsFormula {
    /// Parameter names and the document pointers they are bound to, in
    /// declaration order.
    pub params: Vec<(String, Pointer)>,
    /// The complete function expression handed to the engine.
    source: Arc<str>,
    /// Set when the body exceeds a size cap; reported at evaluation time so
    /// that a stored formula can never make the document unloadable.
    rejected: Option<String>,
}

/// Does `expr` use the JavaScript formula form (`js` followed by `(`)?
pub fn is_js_formula(expr: &str) -> bool {
    expr.trim_start()
        .strip_prefix("js")
        .is_some_and(|rest| rest.trim_start().starts_with('('))
}

/// Parse `js(name = /pointer, ...) { body }`. Only the header is validated
/// here; the body is checked by the engine when the formula is evaluated.
pub fn parse(expr: &str) -> Result<JsFormula, String> {
    let chars: Vec<char> = expr.trim().chars().collect();
    let mut i = 2; // past `js`, guaranteed by `is_js_formula`
    let skip_ws = |i: &mut usize| {
        while chars.get(*i).is_some_and(|c| c.is_whitespace()) {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    if chars.get(i) != Some(&'(') {
        return Err("expected `(` after `js`".into());
    }
    i += 1;

    let mut params: Vec<(String, Pointer)> = Vec::new();
    skip_ws(&mut i);
    if chars.get(i) == Some(&')') {
        i += 1;
    } else {
        loop {
            skip_ws(&mut i);
            let start = i;
            while chars
                .get(i)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
            {
                i += 1;
            }
            let name: String = chars[start..i].iter().collect();
            if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
                return Err("expected a parameter name".into());
            }
            if params.iter().any(|(n, _)| *n == name) {
                return Err(format!("duplicate parameter `{name}`"));
            }
            skip_ws(&mut i);
            if chars.get(i) != Some(&'=') {
                return Err(format!("expected `= /pointer` after parameter `{name}`"));
            }
            i += 1;
            skip_ws(&mut i);
            let text = match chars.get(i) {
                // Quoted, for pointers containing whitespace, `,` or `)`.
                Some(&quote @ ('\'' | '"')) => {
                    i += 1;
                    let mut s = String::new();
                    loop {
                        match chars.get(i) {
                            None => return Err("unterminated string".into()),
                            Some('\\') => {
                                match chars.get(i + 1) {
                                    Some(&e) => s.push(e),
                                    None => return Err("unterminated string".into()),
                                }
                                i += 2;
                            }
                            Some(&e) if e == quote => {
                                i += 1;
                                break;
                            }
                            Some(&e) => {
                                s.push(e);
                                i += 1;
                            }
                        }
                    }
                    s
                }
                _ => {
                    let start = i;
                    while chars
                        .get(i)
                        .is_some_and(|c| !c.is_whitespace() && *c != ',' && *c != ')')
                    {
                        i += 1;
                    }
                    chars[start..i].iter().collect()
                }
            };
            if !text.starts_with('/') || text == "/" {
                return Err(format!(
                    "parameter `{name}` must be bound to a pointer such as `/a/b`"
                ));
            }
            let ptr = Pointer::parse(&text).map_err(|e| e.to_string())?;
            params.push((name, ptr));
            skip_ws(&mut i);
            match chars.get(i) {
                Some(',') => i += 1,
                Some(')') => {
                    i += 1;
                    break;
                }
                _ => return Err("expected `,` or `)` in the parameter list".into()),
            }
        }
    }

    skip_ws(&mut i);
    if chars.get(i) != Some(&'{') {
        return Err("expected `{` to start the function body".into());
    }
    if chars.len() < i + 2 || chars[chars.len() - 1] != '}' {
        return Err("expected `}` to end the function body".into());
    }
    let body: String = chars[i + 1..chars.len() - 1].iter().collect();

    let brackets = body.chars().filter(|c| "([{".contains(*c)).count();
    let rejected = if body.len() > MAX_BODY_BYTES {
        Some(format!(
            "js: body is {} bytes; the limit is {MAX_BODY_BYTES}",
            body.len()
        ))
    } else if brackets > MAX_BODY_BRACKETS {
        Some(format!(
            "js: body has {brackets} opening brackets; the limit is {MAX_BODY_BRACKETS}"
        ))
    } else {
        None
    };

    let names: Vec<&str> = params.iter().map(|(n, _)| n.as_str()).collect();
    // The body stays on the first line so engine-reported line numbers match
    // the formula text; the newline keeps a trailing `//` comment harmless.
    let source = format!(
        "(function({}) {{ \"use strict\"; {body}\n}})",
        names.join(", ")
    );
    Ok(JsFormula {
        params,
        source: source.into(),
        rejected,
    })
}

/// Evaluate `formula` with one argument per parameter; `None` (the pointer
/// resolves to nothing) is passed as `undefined`.
pub fn eval(formula: &JsFormula, args: Vec<Option<Value>>) -> Result<Value, String> {
    if let Some(msg) = &formula.rejected {
        return Err(msg.clone());
    }
    call(formula.source.clone(), args, TIME_LIMIT)
}

// ------------------------------------------------------------ worker thread

struct Job {
    source: Arc<str>,
    args: Vec<Option<Value>>,
    reply: mpsc::Sender<Reply>,
}

struct Reply {
    result: Result<Value, String>,
    /// The engine panicked; its thread is exiting and must be replaced.
    retire: bool,
}

/// The current evaluation thread, started on first use. The lock is held
/// for a whole evaluation, so evaluations run one at a time.
static WORKER: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
static LIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct LiveGuard;

impl Drop for LiveGuard {
    fn drop(&mut self) {
        LIVE_WORKERS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn spawn_worker() -> Result<mpsc::Sender<Job>, String> {
    if LIVE_WORKERS.fetch_add(1, Ordering::SeqCst) >= MAX_WORKERS {
        LIVE_WORKERS.fetch_sub(1, Ordering::SeqCst);
        return Err(format!(
            "js: engine busy: {MAX_WORKERS} evaluations are still running past the time limit"
        ));
    }
    let guard = LiveGuard;
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("visijson-js".into())
        .stack_size(STACK_BYTES)
        .spawn(move || {
            let _guard = guard;
            for job in rx {
                let outcome = catch_unwind(AssertUnwindSafe(|| run(&job.source, &job.args)));
                let retire = outcome.is_err();
                let result =
                    outcome.unwrap_or_else(|_| Err("js: the JavaScript engine panicked".into()));
                let _ = job.reply.send(Reply { result, retire });
                if retire {
                    break;
                }
            }
        })
        .map(|_| tx)
        .map_err(|e| format!("js: cannot start the engine thread: {e}"))
}

fn call(source: Arc<str>, args: Vec<Option<Value>>, limit: Duration) -> Result<Value, String> {
    let mut slot = WORKER.lock().unwrap_or_else(|e| e.into_inner());
    let (reply, replies) = mpsc::channel();
    let mut job = Job {
        source,
        args,
        reply,
    };
    if let Some(tx) = slot.as_ref() {
        match tx.send(job) {
            Ok(()) => return wait(&mut slot, &replies, limit),
            Err(mpsc::SendError(unsent)) => {
                job = unsent;
                *slot = None;
            }
        }
    }
    let tx = spawn_worker()?;
    tx.send(job)
        .map_err(|_| "js: the engine thread exited".to_string())?;
    *slot = Some(tx);
    wait(&mut slot, &replies, limit)
}

fn wait(
    slot: &mut Option<mpsc::Sender<Job>>,
    replies: &mpsc::Receiver<Reply>,
    limit: Duration,
) -> Result<Value, String> {
    match replies.recv_timeout(limit) {
        Ok(reply) => {
            if reply.retire {
                *slot = None;
            }
            reply.result
        }
        // A thread cannot be killed. Dropping its sender abandons it: it
        // exits once the evaluation it is stuck in returns, and the next
        // evaluation starts a fresh thread.
        Err(RecvTimeoutError::Timeout) => {
            *slot = None;
            Err(format!(
                "js: timed out after {} ms",
                limit.as_millis().max(1)
            ))
        }
        Err(RecvTimeoutError::Disconnected) => {
            *slot = None;
            Err("js: the engine thread exited".into())
        }
    }
}

// --------------------------------------------------------------- evaluation

/// `Date` reads this instead of the system clock: results must not depend
/// on when a formula happens to be evaluated.
struct FrozenClock;

impl Clock for FrozenClock {
    fn now(&self) -> JsInstant {
        JsInstant::new(0, 0)
    }

    fn system_time_millis(&self) -> i64 {
        0
    }
}

struct Hooks;

impl HostHooks for Hooks {
    fn ensure_can_compile_strings(
        &self,
        _realm: Realm,
        _parameters: &[JsString],
        _body: &JsString,
        _direct: bool,
        _context: &mut Context,
    ) -> JsResult<()> {
        // Code built at run time would bypass the source-size caps.
        Err(JsNativeError::eval()
            .with_message("eval and Function are not available in formulas")
            .into())
    }

    fn local_timezone_offset_seconds(&self, _unix_time_seconds: i64) -> i32 {
        0
    }

    fn max_buffer_size(&self, _context: &mut Context) -> u64 {
        MAX_BUFFER_BYTES
    }
}

/// Removes the globals whose behavior is not a function of the inputs, and
/// yields the pristine `JSON.stringify` for converting the result.
const PRELUDE: &str = "delete Math.random; delete globalThis.WeakRef; \
    delete globalThis.FinalizationRegistry; delete globalThis.SharedArrayBuffer; \
    delete globalThis.Atomics; JSON.stringify";

fn run(source: &str, args: &[Option<Value>]) -> Result<Value, String> {
    let mut context = Context::builder()
        .can_block(false)
        .clock(Rc::new(FrozenClock))
        .host_hooks(Rc::new(Hooks))
        .instructions_remaining(INSTRUCTION_BUDGET)
        .build()
        .map_err(|e| describe(&e, None))?;
    let ctx = &mut context;
    ctx.runtime_limits_mut()
        .set_recursion_limit(RECURSION_LIMIT);

    let stringify = ctx
        .eval(Source::from_bytes(PRELUDE))
        .ok()
        .and_then(|v| v.as_callable())
        .ok_or("js: engine setup failed")?;
    let function = ctx
        .eval(Source::from_bytes(source))
        .map_err(|e| describe(&e, Some(ctx)))?
        .as_callable()
        .ok_or("js: the body must be the body of a single function")?;

    let mut js_args = Vec::with_capacity(args.len());
    for arg in args {
        js_args.push(match arg {
            Some(v) => JsValue::from_json(v, ctx).map_err(|e| describe(&e, Some(ctx)))?,
            None => JsValue::undefined(),
        });
    }
    let out = function
        .call(&JsValue::undefined(), &js_args, ctx)
        .map_err(|e| describe(&e, Some(ctx)))?;

    // The result crosses as JSON.stringify would write it (`toJSON` is
    // honored; nested undefined/functions drop out of objects and become
    // null in arrays; nested non-finite numbers become null), except that
    // top-level values with no JSON form are settled here.
    if out.is_undefined() {
        return Ok(Value::Null);
    }
    if out.as_number().is_some_and(|n| !n.is_finite()) {
        return Err("js: result is not finite".into());
    }
    if out.is_callable() {
        return Err("js: result is a function".into());
    }
    if out.is_symbol() {
        return Err("js: result is a symbol".into());
    }
    if out.as_promise().is_some() {
        return Err("js: result is a Promise; async code is not supported".into());
    }
    let text = stringify
        .call(&JsValue::undefined(), &[out], ctx)
        .map_err(|e| describe(&e, Some(ctx)))?;
    let Some(text) = text.as_string() else {
        return Ok(Value::Null); // a `toJSON` that returned undefined
    };
    if text.len() > MAX_RESULT_BYTES {
        return Err(format!(
            "js: result is larger than {MAX_RESULT_BYTES} bytes of JSON"
        ));
    }
    serde_json::from_str(&text.to_std_string_lossy())
        .map_err(|e| format!("js: result is not storable: {e}"))
}

/// One line for an engine error: `js: TypeError: ...`, without the stack
/// trace Boa's own formatting appends.
fn describe(err: &JsError, ctx: Option<&mut Context>) -> String {
    let msg = match err.as_engine() {
        Some(EngineError::NoInstructionsRemain) => {
            format!("instruction budget of {INSTRUCTION_BUDGET} exceeded")
        }
        Some(EngineError::RuntimeLimit(RuntimeLimitError::Recursion)) => {
            format!("more than {RECURSION_LIMIT} nested calls")
        }
        Some(other) => other.to_string(),
        None => match (err.as_native(), err.as_opaque(), ctx) {
            (Some(native), _, _) => format!("{}: {}", native.kind(), native.message()),
            (None, Some(thrown), Some(ctx)) => match err.try_native(ctx) {
                Ok(native) => format!("{}: {}", native.kind(), native.message()),
                Err(_) => match thrown.to_string(ctx) {
                    Ok(s) => format!("uncaught {}", s.to_std_string_lossy()),
                    Err(_) => "uncaught exception".into(),
                },
            },
            _ => err.to_string(),
        },
    };
    let line = msg.lines().next().unwrap_or_default().trim_end();
    format!("js: {}", line.trim_end_matches(':'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run_js(expr: &str, args: Vec<Option<Value>>) -> Result<Value, String> {
        eval(&parse(expr).unwrap(), args)
    }

    #[test]
    fn header_binds_names_to_pointers() {
        let f = parse("js(a = /bugzilla, b = \"/other/hi there\", $c=/x/0) { return 1 }").unwrap();
        let got: Vec<(String, String)> = f
            .params
            .iter()
            .map(|(n, p)| (n.clone(), p.to_string()))
            .collect();
        assert_eq!(
            got,
            vec![
                ("a".to_string(), "/bugzilla".to_string()),
                ("b".to_string(), "/other/hi there".to_string()),
                ("$c".to_string(), "/x/0".to_string()),
            ]
        );
        assert!(parse("js() { return 1 }").unwrap().params.is_empty());
    }

    #[test]
    fn malformed_headers_are_parse_errors() {
        for bad in [
            "js(a) { return 1 }",
            "js(a = 5) { return 1 }",
            "js(a = /) { return 1 }",
            "js(a = /x, a = /y) { return 1 }",
            "js(1a = /x) { return 1 }",
            "js(a = /x,) { return 1 }",
            "js(a = /x) return 1",
            "js(a = /x) { return 1 } + 2",
            "js(a = /x",
        ] {
            assert!(parse(bad).is_err(), "should not parse: {bad}");
        }
    }

    #[test]
    fn values_cross_as_json() {
        let out = run_js(
            "js(a = /a, b = /b) { return {sum: a.n + b[1], missing: undefined, f() {}, \
             list: [undefined, NaN, 1.5], when: new Date(0)} }",
            vec![Some(json!({"n": 2})), Some(json!([10, 20]))],
        )
        .unwrap();
        assert_eq!(
            out,
            json!({"sum": 22, "list": [null, null, 1.5], "when": "1970-01-01T00:00:00.000Z"})
        );
        // No return value, and a missing input, are both JSON null.
        assert_eq!(run_js("js() { }", vec![]).unwrap(), Value::Null);
        assert_eq!(
            run_js("js(a = /gone) { return a === undefined }", vec![None]).unwrap(),
            json!(true)
        );
    }

    #[test]
    fn unrepresentable_results_are_errors() {
        for (body, want) in [
            ("return 1 / 0", "js: result is not finite"),
            ("return () => 1", "js: result is a function"),
            ("return Symbol('s')", "js: result is a symbol"),
            ("return Promise.resolve(1)", "js: result is a Promise"),
            ("return 10n", "js: TypeError"),
            ("const o = {}; o.self = o; return o", "js: TypeError"),
        ] {
            let err = run_js(&format!("js() {{ {body} }}"), vec![]).unwrap_err();
            assert!(err.starts_with(want), "{body}: got {err}");
        }
    }

    #[test]
    fn body_errors_are_one_line() {
        let err = run_js("js(a = /a) { return a.b.c }", vec![Some(json!({}))]).unwrap_err();
        assert!(err.starts_with("js: TypeError: "), "got {err}");
        assert!(!err.contains('\n'), "got {err}");
        assert_eq!(
            run_js("js() { throw new RangeError('too big') }", vec![]).unwrap_err(),
            "js: RangeError: too big"
        );
        assert_eq!(
            run_js("js() { throw 'boom' }", vec![]).unwrap_err(),
            "js: uncaught boom"
        );
        let err = run_js("js() { return ] }", vec![]).unwrap_err();
        assert!(err.starts_with("js: SyntaxError: "), "got {err}");
        // Strict mode: a typo'd assignment is an error, not a new global.
        let err = run_js("js() { total = 1; return total }", vec![]).unwrap_err();
        assert!(err.starts_with("js: ReferenceError: "), "got {err}");
    }

    #[test]
    fn runaway_bodies_hit_a_budget() {
        assert_eq!(
            run_js("js() { while (true) {} }", vec![]).unwrap_err(),
            format!("js: instruction budget of {INSTRUCTION_BUDGET} exceeded")
        );
        assert_eq!(
            run_js("js() { const f = () => f(); return f() }", vec![]).unwrap_err(),
            format!("js: more than {RECURSION_LIMIT} nested calls")
        );
        // The budget error cannot be swallowed by the body.
        let err = run_js(
            "js() { try { while (true) {} } catch (e) { return 'caught' } }",
            vec![],
        )
        .unwrap_err();
        assert!(err.contains("instruction budget"), "got {err}");
        // And the engine is intact for the next formula.
        assert_eq!(run_js("js() { return 1 + 1 }", vec![]).unwrap(), json!(2));
    }

    #[test]
    fn time_limit_abandons_the_evaluation() {
        // Catastrophic backtracking runs inside the regex engine, where the
        // instruction budget cannot see it.
        let f = parse("js() { return /(a+)+$/.test('a'.repeat(27) + '!') }").unwrap();
        let err = call(f.source.clone(), vec![], Duration::from_millis(100)).unwrap_err();
        assert_eq!(err, "js: timed out after 100 ms");
        // A fresh thread serves the next evaluation while that one finishes.
        assert_eq!(run_js("js() { return 'ok' }", vec![]).unwrap(), json!("ok"));
    }

    #[test]
    fn no_host_access_and_no_nondeterminism() {
        let out = run_js(
            "js() { return [typeof console, typeof fetch, typeof setTimeout, typeof require, \
             typeof process, typeof Math.random, typeof Atomics, typeof WeakRef, \
             Date.now(), new Date(2020, 0, 1, 12).getHours(), new Date().getTime()] }",
            vec![],
        )
        .unwrap();
        let u = "undefined";
        assert_eq!(out, json!([u, u, u, u, u, u, u, u, 0, 12, 0]));
        for body in ["return eval('1 + 1')", "return new Function('return 1')()"] {
            let err = run_js(&format!("js() {{ {body} }}"), vec![]).unwrap_err();
            assert!(err.starts_with("js: EvalError: "), "{body}: got {err}");
        }
    }

    #[test]
    fn evaluations_share_no_state() {
        let poison = "js() { globalThis.leak = 1; Array.prototype.leak = 1; \
                      Object.prototype.leak = 1; JSON.stringify = () => '\"hijacked\"'; return 1 }";
        assert_eq!(run_js(poison, vec![]).unwrap(), json!(1));
        let probe = "js() { return [typeof leak, [].leak === undefined, ({}).leak === undefined] }";
        assert_eq!(
            run_js(probe, vec![]).unwrap(),
            json!(["undefined", true, true])
        );
    }

    #[test]
    fn oversized_bodies_are_rejected_without_reaching_the_engine() {
        // Deepest nesting the caps allow: must parse and compile without
        // exhausting the evaluation thread's stack.
        let n = MAX_BODY_BRACKETS;
        let deep = format!("js() {{ return {}1{} }}", "(".repeat(n), ")".repeat(n));
        assert_eq!(run_js(&deep, vec![]).unwrap(), json!(1));
        let n = MAX_BODY_BYTES - 16;
        let unary = format!("js() {{ return {}1 }}", "!".repeat(n));
        assert_eq!(run_js(&unary, vec![]).unwrap(), json!(n.is_multiple_of(2)));

        let n = MAX_BODY_BRACKETS + 1;
        let too_deep = format!("js() {{ return {}1{} }}", "(".repeat(n), ")".repeat(n));
        let err = run_js(&too_deep, vec![]).unwrap_err();
        assert!(err.contains("opening brackets"), "got {err}");
        let too_long = format!("js() {{ return '{}' }}", "x".repeat(MAX_BODY_BYTES));
        let err = run_js(&too_long, vec![]).unwrap_err();
        assert!(err.contains("bytes; the limit is"), "got {err}");
    }
}
