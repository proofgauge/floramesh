"""Numeric split rule tests; physical mesh junctions are a separate matter."""
import math
import warnings

import numpy as np
import pytest

from floramesh import pipe_model_child_radii


@pytest.mark.parametrize("radius,weights", [
    (float("nan"), [1., 2.]), (float("inf"), [1., 2.]), (0., [1.]), (-1., [1.]),
    (True, [1.]), ("1", [1.]), (1+1j, [1.]), ([1.], [1.]), (1., []),
    (1., [0.,1.]), (1., [-1., 1.]), (1., [float("inf"),1.]),
    (1., [float("nan"),1.]), (1., [[1.,2.],[3.,4.]]), (1., [1+1j,2.]),
    (1., [True,False]), (1., [True,1.0]), (1., [1,np.bool_(True)]),
    (1., np.ma.array([1.,2.], mask=[False,True])), (np.ma.array(1.,mask=True), [1.]),
    (1., [1.,np.ma.masked]), (1., [1.,np.array(True)]), (1., [1.,np.ma.array(2.)]),
    (1., ["1","2"]), (1., 1.),
])
def test_split_rejects_invalid_inputs_without_warnings(radius, weights):
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            pipe_model_child_radii(radius,weights)
        assert not messages


def test_ordinary_valid_outputs_exact_legacy():
    rng=np.random.default_rng(7)
    for _ in range(512):
        p=float(rng.uniform(.001,5))
        w=rng.uniform(.01,5,size=int(rng.integers(1,18)))
        prior=p*np.sqrt(w/np.sum(w))
        assert pipe_model_child_radii(p,w).tobytes()==prior.tobytes()


def test_extreme_overflow_sum_and_small_weight_ratio_remain_positive():
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        x=pipe_model_child_radii(1e200,[1e308,1e308])
        assert np.allclose(x/1e200,math.sqrt(.5),rtol=1e-15)
        v=pipe_model_child_radii(1.,[np.nextafter(0.,1.),1e308])
        assert 0.<v[0]<1e-310 and v[1]==1.
        v2=pipe_model_child_radii(1e300,[np.nextafter(0.,1.),1e308])
        assert np.isclose(v2[0],1e300*math.sqrt(np.nextafter(0.,1.))/math.sqrt(1e308),rtol=1e-14)
        assert v2[1]==1e300
        assert not messages


def test_equally_tiny_parent_impossible_split_fails_closed():
    tiny=np.nextafter(0.,1.)
    assert pipe_model_child_radii(tiny,[1.])[0]==tiny
    with pytest.raises(ValueError,match="not representable"):
        pipe_model_child_radii(tiny,[1.,1.])


def test_scaled_valid_area_invariant():
    for radius in (1e-160,.5,1e160,1e300):
        for weights in ([1.,2.,4.],[1e-300,1e300],[1e308,1e308]):
            try:
                result=pipe_model_child_radii(radius,weights)
            except ValueError:
                # A very small parent with extremely imbalanced weights
                # requests a child below representable range.
                assert radius==1e-160 and weights==[1e-300,1e300]
                continue
            assert (result>0).all() and (result<=radius).all()
            assert abs(float(np.sum((result/radius)**2))-1)<1e-12


def test_subnormal_weight_fraction_does_not_round_before_square_root():
    tiny=np.nextafter(0.,1.)
    for p in (1.,1e300):
        x=pipe_model_child_radii(p,[1.5,tiny])
        expected=(p*math.sqrt(tiny))/math.sqrt(1.5)
        assert np.isclose(x[1],expected,rtol=1e-14,atol=0.)
