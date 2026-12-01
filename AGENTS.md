# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## Project

bartz (BART vectoriZed) — a fast implementation of Bayesian Additive Regression Trees (BART) in JAX. Trees are stored as heap arrays for efficient vectorized operations via `jit`/`vmap`/`lax.scan`. See `docs/math/full.tex` for a math reference.

## Commands

All our development commands are make targets. All make targets use `uv run` under the hood.

## Directory layout

We often use a worktree-first layout where the directory bartz/ is not a worktree, while each subdirectory bartz/foo, bartz/bar, etc. is a worktree. When started from a subdirectory, stay there, and don't try to read/access stuff outside of the worktree.

## Workflow

To check the code you write:
- `make lint`
    - cheap to run, unleashes all linters on everything
    - stage new files you created because the linter only sees files tracked by git
    - don't show your work without this first!
- when changing/writing documentation for public stuff:
    - run `make docs`
    - check the html documentation is fine
        - the stuff that breaks most often is type hints, return ones in particular
- run the unit tests relevant to your code changes with `uv run pytest ...`
    - if you change the fields of a `@serializable` class, run `tests/test_npz.py`
    - not all tests right away because the full test suite takes a long time to run
- at the end of debugging, run the full test suite to check everything works
    - use `uv run pytest`; we have a `make tests`, but its config is pretty heavy on a laptop and blocks other agents/people working in parallel
    - skip this if you think the focused tests were sufficient for a surgical change
- do not update changelog, we write it before release

## Architecture

**Source layout:** `src/bartz/`

| Module | Role |
|---|---|
| `_interface.py` | `Bart` class — high-level public API |
| `BART/` | R BART3-compatible wrappers (`mc_gbart`, `gbart`). The purpose of `mc_gbart` is to maintain a stable interface matching the R BART3 package; when modifying the library internals, adapt `mc_gbart`'s implementation to fit while preserving its external interface. |
| `stochtree/` | stochtree-compatible wrapper `BARTModel`, stable compatibility interface like BART3 |
| `mcmcstep/` | MCMC state (`State`, `Forest`, `StepConfig`), `init`, `step` |
| `mcmcloop/` | MCMC loop orchestration (`run_mcmc`, `evaluate_trace`) |
| `grove/` | Decision tree operations on heap arrays (leaves, splits, traversal) |
| `prepcovars/` | Covariate preprocessing (binning, standardization, R format parsing) |
| `_jaxext/` | JAX utility extensions (vmap, dtypes, device helpers, `scipy/` subpackage) |
| `debug/` | Trace validation, prior sampling, R↔bartz tree conversion |
| `testing/` | `DGP` and `gen_data` for synthetic datasets |

**Data flow:** covariates → `prepcovars` → `mcmcstep.init` → `mcmcloop.run_mcmc` (calls `mcmcstep.step` per iteration) → `RunMCMCResult` with posterior tree samples

State objects are immutable `equinox.Module` dataclasses. Multi-device parallelism via `jax.sharding`.

Interface hierarchy:
- compatibility wrappers `mc_gbart`, `gbart`, `BARTModel`
    - main user interface `Bart`
        - MCMC setup `init()`, MCMC runner `run_mcmc()`
            - MCMC step `step()`

## VCS style

- **Commit messages**
    - <= 50 characters wide description
    - <= 72 characters wide body
    - conventional commits style
- **PR description**
    - study the diff, don't just trust the commit messages (since stuff may have been reverted or altered over the course of development)
    - reason about what is the main purpose of the PR and open with that
        - understanding a description is easier if it opens with the point
        - don't just list all changes mechanically
    - keep it short, short, short
    - no hard wrap, each paragraph on one physical line (github UI preserves source newlines, let it soft wrap instead)
    - don't include a "test plan". you are not going to actually follow it anyway
    - remember to include your "Generated with ..." attribution footer

## Code style

- **Formatter/linter:** ruff with single quotes
- **Imports:** generally use `from foo import bar` (relative import) instead of `import foo; foo.bar`
    - but for some heavily used big (sub)modules, e.g., `from jax import random; random.foo` is preferred to `from jax.random import foo, foo1, foo2, ..., foo999999`.
- **Headers** All source files carry an MIT copyright header
    - when creating a new file, use only the current year for the copyright notice
- **docstrings:**
    - numpy convention
    - class attributes documented individually with string just below (not in class docstring)
        - but not global variables
    - keep docstrings short, don't fill them with implementation details
        - related: no redundant comments, if the code is readable, it's self-documenting
        - docstrings and comments shall be _timeless_, not a narration of the development work
        - again, BE BRIEF, humans read slower than you!
    - keep private/internal docstrings short or absent if they are so already
    - keep return value description relatively short and strictly on one line, html render garbles it otherwise
    - do _not_ use colons `:` on the first line of a docstring, it trips napoleon
- **jax** conventions:
    - don't cast to jax arrays things which are already jax arrays (e.g., notice type hints or previous casts)
    - avoid explicit jax types if not necessary, e.g., do `jnp.ones(shape)` instead of `jnp.ones(shape, jnp.float32)`, `1.0` instead of `jnp.float32(1.0)` (unless we need a strong type to auto-cast unsanitized arrays), etc.
        - you can also pass python scalars or numpy arrays to jax-jitted functions and they will be converted
    - try to unify code paths by clever usage of array indexing/broadcasting/axes, e.g., `x[..., i]` will work both if x is 2d or 1d, many places in the library use such tricks
    - indexing/shape conventions that improve readability and implicitly check for shape errors:
        - to get an axis length in an array, use tuple unpacking, e.g.: `_, _, k = x.shape`, `*_, l, _ = y.shape`
        - to index into an array, keep all dimensions explicit, e.g.: `x[0, :]`, `y[..., :, :, 4, :]`
        - to remove an axis of size 1, use `x.squeeze(axis)`, not `x[0]`
            - this implicitly asserts the axis _does_ have size 1
    - use `array.item()` to cast a size-1 array to a scalar python type
        - also works for numpy/jax scalars, `jnp.float32(x).item()` is valid
        - you often don't even need to convert to python scalars, just use jax 0d arrays directly, e.g., `if x: ...` where `x` is a 0d bool array
    - use our custom `from bartz._jaxext import split` instead of `random.split` generally
        - `split` is a class and you use it like this: `keys = split(key); x = random.gen(keys.pop(), ...); y = vmapped_func(keys.pop(1000), ...)`
        - don't pass a `split` object to functions, follow the jax convention that the first argument is a single random key
    - use jnp.square(x), jnp.sqrt(x), lax.rsqrt(x), jnp.reciprocal(x) instead of x**2, x**0.5, x**-0/5, 1/x
    - jax supports in-place operators (which actually create new arrays), use them
        - for example, do `x += ...`, not `x = x + ...` where `x` is a jax array
    - use `None` instead of `jnp.newaxis`
- other **python** conventions:
    - use dicts as if they were frozendicts when possible: e.g., do `d = dict(d, a=1, b=2)` to set values instead of `d['a'] = 1` or `d.update(a=1)`, safer
        - other useful pattern: `d = dict(**d, a=1, b=2)` to check the keys are not already present
        - related: prefer tuples to lists
        - related: make all dataclasses frozen unless you really need mutability
    - type annotations:
        - do not stringify type annotations
        - jaxtyping for array shapes (`Float32[Array, 'n p']`)
            - space before single-axis annotation `Float32[Array, ' n']` because of linter bug
            - don't use '...' to indicate arbitrary shape in _public_ stuff that ends up in the html doc
                - the type html renderer garbles them
                - they are fine and convenient in non-public stuff
        - type hints in signatures, not in docstrings
            - but when returning multiple values, copy the type hints verbatim in the return values list, because the html doc type render does not support multi-valued return natively
        - separate overloads with blank lines, don't bunch them on the function
        - use `kw: dict = dict(...); f(**kw)` to make ty happy when it complains about expanding kwargs in calls; the generic `: dict` type hint stops type inference on the values
    - _src-like layout: modules only contain the public symbols, imported from an implementation submodule
        - because of this, don't prepend redundant underscores to private functions: they stay private anyway
    - prefer `if ...: return; else: return` to early returns
        - if-else block are much easier to read visually for a human, even if redundant due to returns
        - other angle: `return` is a bit like a goto, bad habit to use mid-function
        - of course for some cases it's obviously super-convenient to return early from a big function, should be clear when it happens
- **WORKAROUND markers:** we support comments like `# WORKAROUND(jax<99): remove this patch when we bump jax to v99`, enforced by `make lint` checking the oldest supported version of the package
    - also works with python versions
    - also valid for bartz itself, in the context of benchmarking code

## Testing

- pytest, we use parametrization and subtests a lot
- global `keys` fixture provides deterministic per-test JAX random keys (use `keys.pop()`)
    - always use this to produce the seeds, don't hardcode seeds
    - to seed non-jax stuff, do `from tests.util import int_seed; int_seed(keys.pop())`
    - inline `keys.pop()` instead of assigning it to a local---less chance of re-using the key by mistake
    - use `keys.pop(num)` instead of `random.split(keys.pop(), num)`, shortcut
    - don't pass `keys` to helper functions, pass a single key and split again in the function
- Custom pytest options: `--platform` (cpu/gpu/auto), `--num-cpu-devices` (sets up jax virtual cpu devices)
- To compare vectors/matrices/tensors, use `tests.util.assert_close_matrices` instead of numpy's `assert_allclose`
    - use `rtol` in test comparisons, add `atol` only if necessary (comparison of values that are near zero on some relevant scale)
    - there's also `assert_different_matrices` to check things are not equal, this requires to set both atol and rtol which are +inf by default
- in general prefer `assert_` functions from `tests.util` and `numpy.testing` to plain `assert` if appropriate
- use `bartz.testing` utilities to generate data
- in general we care about rng-invariance under equivalent settings, but not across versions of bartz
    - typical case: say `f(key, baz=None)` is a fast path for `f(key, baz=0.0)`, then they should return the same result up to float precision, if `key` is the same. But the randomness can change from one commit to the other.
- our unit tests are slow, so be mindful of their efficiency, but...
    - test suite running time is dominated by _jax compilation_, not _running calculations_
    - jax caches compilation based on static args and _array sizes_, thus to make a test fast, re-use helpers and magical size constants
        - most important example: in `test_interface.py`, it's almost free to define a new test that uses the `bkw` fixture and invokes `Bart(**bkw.kw)`, even if this runs Bart a bunch of times for the parametrized variants. Instead, altering static params/sizes or rolling custom arguments will trigger a recompilation.
- problems on gpu
    - nondeterminism: reductions are nondeterministic, so the results change a bit, and comparisons that are exact on cpu typically can't be on gpu
        - note: enabling deterministic ops is not a solution, because:
            - it's not reliable enough by experience
            - it's not the condition library code actually runs in, so it's not a robust testing solution
            - it's too slow
    - lower accuracy: many ops are less accurate than cpu by default
        - this is fine and we have helper functions in `util` to lower test tolerances on gpu when necessary

## Benchmarks

- in `benchmarks/`, import APIs used for scaffolding (utilities) from `benchmarks.latest_bartz` (auto-updated vendored copy), while import from `bartz` (changes version during benchmark run) only the stuff to benchmark
- after editing benchmarks, test them with `make asv-quick ARGS='--bench <pattern>'` or equivalent
