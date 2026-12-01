"""Bounded, lazy public-JAX compilation for explicitly supplied window data.

Entries own programs, never window arrays or results. Each bound window owns
an immutable JAX snapshot of its data. Keys contain static numerical settings,
parameterization, and the complete input PyTree/shape/dtype signature. This
module neither formats nor interprets JAX programs.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np

from estimation.slam_window_objective import (
    COVARIANCE_TOLERANCE, _prepare_slam_window_data, evaluate_slam_window,
)


@dataclass(frozen=True)
class ProgramSettings:
    coefficient_count: int
    parameterization: str = 'identity'
    min_range: float = 1e-8
    covariance_tolerance: float = COVARIANCE_TOLERANCE


def map_coefficients(z, settings):
    z = jnp.asarray(z, dtype=jnp.float64)
    n = settings.coefficient_count//2
    expected = {'identity': 2*n, 'reserved': 2*(n-1), 'constant': 2}
    if settings.parameterization not in expected or z.shape != (expected[settings.parameterization],):
        raise ValueError('parameter shape does not match declared coefficient mapping')
    if settings.parameterization == 'constant':
        return jnp.repeat(z, n)
    if settings.parameterization == 'reserved':
        channels = z.reshape(2, n-1)
        return jnp.concatenate((channels, channels[:, -1:]), axis=1).reshape(-1)
    return z


def input_signature(value):
    leaves, tree = jax.tree_util.tree_flatten(value)
    return tree, tuple((tuple(x.shape), np.dtype(x.dtype).str,
                        bool(getattr(x, 'weak_type', False)), getattr(x, 'sharding', None)) for x in leaves)


class PreparedProgramCache:
    """Single-threaded LRU; diagnostics bound to 128 events, entries to maxsize.

    Compilation is explicit and counted per program kind. Evaluation-only
    callers never construct an AD transform. Live bound handles can outlive an
    LRU eviction; only cache-owned references are bounded by maxsize.
    """
    def __init__(self, maxsize=16):
        if not isinstance(maxsize, int) or maxsize < 1:
            raise ValueError('maxsize must be a positive integer')
        self.maxsize = maxsize
        self.entries = OrderedDict()
        self.events = deque(maxlen=128)
        self.hits = self.misses = self.evictions = 0
        self.counts = {kind: dict(traces=0, compilations=0) for kind in (
            'evaluation', 'value_gradient', 'reference')}

    def acquire(self, settings, parameters, data, kind='evaluation'):
        if not jax.config.x64_enabled:
            raise RuntimeError('Prepared SLAM requires JAX float64')
        if kind not in self.counts:
            raise ValueError('unknown program kind')
        start = time.perf_counter()
        parameters = jnp.asarray(parameters, dtype=jnp.float64)
        sizes = {'identity':settings.coefficient_count, 'reserved':settings.coefficient_count-2,
                 'constant':2}
        if settings.parameterization not in sizes or parameters.shape != (sizes[settings.parameterization],):
            raise ValueError('parameter shape does not match declared coefficient mapping')
        key = (settings, input_signature((parameters, data)), jax.default_backend(),
               jax.config.jax_default_matmul_precision, jax.config.jax_numpy_dtype_promotion,
               jax.config.jax_numpy_rank_promotion, jax.config.jax_default_device,
               jax.config.jax_debug_nans, jax.config.jax_debug_infs, jax.config.jax_enable_checks)
        hit = key in self.entries
        if hit:
            self.hits += 1
            entry = self.entries.pop(key)
            self.entries[key] = entry
        else:
            self.misses += 1
            entry = {}
            self.entries[key] = entry
            if len(self.entries) > self.maxsize:
                self.entries.popitem(last=False)
                self.evictions += 1
        timing = dict(kind=kind, cache_hit=hit, program_reused=kind in entry,
                      trace_seconds=0., lower_seconds=0., compile_seconds=0.)
        if kind not in entry:
            def evaluate(z, runtime):
                return evaluate_slam_window(map_coefficients(z, settings), runtime,
                    coefficient_count=settings.coefficient_count, min_range=settings.min_range,
                    covariance_tolerance=settings.covariance_tolerance)
            if kind == 'evaluation':
                function = evaluate
            elif kind == 'value_gradient':
                function = jax.value_and_grad(lambda z, runtime: evaluate(z, runtime).innovation_quadratic)
            else:
                # Retain the separate AD-through-jitted-evaluator reference path.
                checked_evaluator = jax.jit(evaluate)
                function = jax.value_and_grad(lambda z, runtime: checked_evaluator(z, runtime).innovation_quadratic)
            wrapped = jax.jit(function)
            begin = time.perf_counter()
            traced = wrapped.trace(parameters, data)
            timing['trace_seconds'] = time.perf_counter()-begin
            self.counts[kind]['traces'] += 1
            begin = time.perf_counter()
            lowered = traced.lower()
            timing['lower_seconds'] = time.perf_counter()-begin
            begin = time.perf_counter()
            entry[kind] = lowered.compile()
            timing['compile_seconds'] = time.perf_counter()-begin
            self.counts[kind]['compilations'] += 1
        timing['total_seconds'] = time.perf_counter()-start
        self.events.append(timing.copy())
        return entry[kind], timing

    def diagnostics(self):
        return dict(size=len(self.entries), maxsize=self.maxsize, hits=self.hits,
            misses=self.misses, evictions=self.evictions,
            programs={k:v.copy() for k,v in self.counts.items()}, events=[e.copy() for e in self.events])


DEFAULT_PROGRAM_CACHE = PreparedProgramCache()


class PreparedSlamWindow:
    def __init__(self, data, settings, cache):
        self.data, self.settings, self.cache = data, settings, cache

    @property
    def parameter_count(self):
        return {'identity':self.settings.coefficient_count,
                'reserved':self.settings.coefficient_count-2, 'constant':2}[self.settings.parameterization]

    def __call__(self, parameters):
        """Pure callable for compatibility with arbitrary JAX transformations."""
        return evaluate_slam_window(map_coefficients(parameters, self.settings), self.data,
            coefficient_count=self.settings.coefficient_count, min_range=self.settings.min_range,
            covariance_tolerance=self.settings.covariance_tolerance)

    def program(self, kind='evaluation', initial=None):
        initial = np.zeros(self.parameter_count) if initial is None else initial
        executable, timing = self.cache.acquire(self.settings, initial, self.data, kind)
        # This closure binds this window's data, never a cache entry's prior data.
        runtime = self.data
        return lambda z: executable(z, runtime), timing

    def prepare_scipy(self, bridge, mapping, initial, mapping_kind):
        settings = self.settings
        if mapping_kind == 'constant':
            if settings.parameterization != 'identity':
                raise ValueError('constant mapping requires a full coefficient interface')
            settings = ProgramSettings(settings.coefficient_count, 'constant', settings.min_range,
                                       settings.covariance_tolerance)
        elif mapping_kind != 'identity':
            raise ValueError('explicit supported optimizer mapping required')
        bound = PreparedSlamWindow(self.data, settings, self.cache)
        bridge.mapping = mapping
        bridge.compiled_evaluate, evaluation = bound.program('evaluation', initial)
        bridge.compiled_value_gradient, gradient = bound.program('value_gradient', initial)
        bridge.compiled_reference, reference = bound.program('reference', initial)
        bridge.evaluate = bound
        bridge.value_gradient = bridge.compiled_value_gradient
        bridge.timings = dict(evaluation_compile_seconds=evaluation['compile_seconds'],
            value_gradient_compile_seconds=gradient['compile_seconds'],
            prepared_programs=dict(evaluation=evaluation, value_gradient=gradient, reference=reference))
        bridge.invalid_trials = []; bridge.evaluation_history = []; bridge.cache = {}; bridge.gradient_returns = 0


def prepare_slam_window(arrival, times, command, basis_stages, Qc, measurements,
                        truth_ids, Sigma, mask, *, coefficient_count=14,
                        min_range=1e-8, covariance_tolerance=COVARIANCE_TOLERANCE,
                        parameterization='identity', cache=None, command_stages=None):
    """Snapshot actual data; compile lazily on program()/optimization requests.

    Callbacks must be pure, as in the existing RK4 interface. Evaluate them at
    every *absolute* RK4 stage on the host, including t+dt rather than assuming
    the saved edge has the identical floating-point representation. Supplying
    explicit (steps,4,2) command_stages avoids callback work entirely. No command
    closure or changing numerical data is stored in a compiled cache entry.
    """
    start = time.perf_counter()
    data = _prepare_slam_window_data(arrival, times, command, basis_stages, Qc,
        measurements, truth_ids, Sigma, mask, coefficient_count=coefficient_count,
        min_range=min_range, covariance_tolerance=covariance_tolerance)
    if coefficient_count % 2 or parameterization not in ('identity','reserved','constant'):
        raise ValueError('invalid coefficient count or parameterization')
    if parameterization == 'reserved' and coefficient_count < 4:
        raise ValueError('reserved mapping needs a fitted coefficient in each channel')
    if command_stages is None:
        times = np.asarray(times, dtype=np.float64)
        dt = np.diff(times)
        stages = np.stack((times[:-1], times[:-1]+dt/2, times[:-1]+dt/2, times[:-1]+dt), axis=1)
        command_stages = np.asarray([np.asarray(command(float(t)),dtype=np.float64)
            for t in stages.ravel()], dtype=np.float64).reshape(len(dt),4,2)
    if np.shape(command_stages) != (len(data.times)-1,4,2):
        raise ValueError('command stages must have shape (steps,4,2)')
    data = data._replace(commands=jnp.array(command_stages,dtype=jnp.float64,copy=True))
    bound = PreparedSlamWindow(data, ProgramSettings(coefficient_count, parameterization,
        float(min_range),float(covariance_tolerance)), DEFAULT_PROGRAM_CACHE if cache is None else cache)
    bound.preparation_seconds = time.perf_counter()-start
    return bound
