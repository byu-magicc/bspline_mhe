"""Experimental schedules around the unchanged moving-horizon reference.

Only host-side windows, coefficient maps and prediction continuation live here.
All basis values and EKF/objective equations are reused from validated modules.
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from estimation.moving_horizon import Window, canonical_time, frozen
from estimation.propagation import rk4_stage_times
from estimation.slam_window_objective import make_slam_window_objective
from splines import UniformBasis


POLICIES = ('existing', 'knot_time', 'reserved_interval')


@dataclass(frozen=True)
class SplineDomain:
    start: float
    length: float = 5.
    degree: int = 3
    segments: int = 4

    @property
    def spacing(self):
        return self.length/self.segments

    def basis(self, times):
        elapsed=np.asarray(times,dtype=float)-self.start
        # Resolve roundoff only, never pin the last observation to the domain end.
        for boundary in (0.,self.length):
            tolerance=8*np.spacing(max(1.,abs(self.start),abs(self.start+self.length)))
            elapsed=np.where(np.abs(elapsed-boundary)<=tolerance,boundary,elapsed)
        return UniformBasis(self.degree,self.segments).evaluate(elapsed,self.length)


def repeated_future(parameters):
    """Twelve fitted parameters -> full fourteen coefficients for reserved d=3,M=4.

    Generalizes to any even reduced size. Each channel repeats its own last
    fitted coefficient; no merely weak direction is removed.
    """
    z=jnp.asarray(parameters,dtype=jnp.float64)
    if z.ndim!=1 or z.size%2 or z.size<2:
        raise ValueError('two nonempty equal coefficient blocks required')
    channels=z.reshape(2,-1)
    return jnp.concatenate((channels,channels[:,-1:]),axis=1).reshape(-1)


def fitted_parameters(coefficients):
    return np.asarray(coefficients).reshape(2,-1)[:,:-1].reshape(-1).copy()


def prediction_extension(domain, coefficients):
    """Append one knot and one repeated coefficient without changing history."""
    c=np.asarray(coefficients)
    n=domain.segments+domain.degree
    if c.shape!=(2*n,):
        raise ValueError('coefficient shape does not match spline domain')
    extended=SplineDomain(domain.start,domain.length+domain.spacing,domain.degree,domain.segments+1)
    channels=c.reshape(2,n)
    return extended,np.concatenate((channels,channels[:,-1:]),axis=1).reshape(-1)


def observation_interval(data,start,end):
    """Original rows on (start,end], plus measurement-free boundary nodes.

    Virtual end nodes carry index -1. Observations are never moved/resampled.
    An arrival is a posterior; its boundary row is always empty.
    """
    start,end=(canonical_time(t,data.times) for t in (start,end))
    if not data.times[0]<=start<end<=data.times[-1]:
        raise ValueError('interval outside saved data or empty')
    selected=np.flatnonzero((data.times>start)&(data.times<=end))
    source=selected.copy()
    if not len(selected) or data.times[selected[-1]]!=end:
        source=np.r_[source,-1]
    times=np.r_[start,np.where(source>=0,data.times[np.maximum(source,0)],end)]
    y=np.zeros((len(times),)+data.measurements.shape[1:])
    ids=np.zeros((len(times),)+data.ids.shape[1:],dtype=data.ids.dtype)
    mask=np.zeros((len(times),)+data.mask.shape[1:],bool)
    for target,origin in enumerate(source,1):
        if origin>=0:
            y[target],ids[target],mask[target]=data.measurements[origin],data.ids[origin],data.mask[origin]
    return times,y,ids,mask,source


def policy_window(forward,end,policy,L=5.):
    if policy not in POLICIES:
        raise ValueError('unknown window policy')
    if policy=='existing':
        return forward.window(end,L),SplineDomain(canonical_time(end-L,forward.data.times),L,forward.degree,forward.M)
    spacing=L/forward.M
    start=canonical_time(end-L+(spacing if policy=='reserved_interval' else 0.),forward.data.times)
    times,y,ids,mask,source=observation_interval(forward.data,start,end)
    domain=SplineDomain(start,L,forward.degree,forward.M)
    B=domain.basis(rk4_stage_times(times))
    window=Window(forward.at(start),*(frozen(a) for a in (times,B,y,ids,mask,source)),start,float(times[-1]))
    return window,domain


def interval_window(forward,state,start,end,domain):
    times,y,ids,mask,source=observation_interval(forward.data,start,end)
    B=domain.basis(rk4_stage_times(times))
    return Window(state,*(frozen(a) for a in (times,B,y,ids,mask,source)),start,end)


def evaluator_for(forward,window):
    return make_slam_window_objective(window.arrival,window.times,forward.command,
        window.basis,forward.Qc,window.measurements,window.ids,forward.data.covariance,
        window.mask,coefficient_count=2*window.basis.shape[-1])


def prepared_evaluator_for(forward,window,cache,*,parameterization='identity'):
    from estimation.prepared_slam import prepare_slam_window
    return prepare_slam_window(window.arrival,window.times,forward.command,
        window.basis,forward.Qc,window.measurements,window.ids,forward.data.covariance,
        window.mask,coefficient_count=2*window.basis.shape[-1],cache=cache,
        parameterization=parameterization)


def schedules(data,L=5.,M=4):
    scans=data.times[data.scheduled]
    eligible=np.array([t for t in scans if canonical_time(t-L,data.times)>=data.times[0]])
    if not len(eligible):
        raise ValueError('no complete horizon')
    first=eligible[0]
    knots=first+np.arange(int(np.floor((data.times[-1]-first)/(L/M)))+1)*(L/M)
    knots=np.array([canonical_time(t,data.times) for t in knots])
    return eligible,knots
