"""The PyTorch module `BASFOR`: which parameters it trains, how it bounds them, and that it runs `run`."""

import numpy as np
import pytest

from adbasfor import Output, Param

torch = pytest.importorskip("torch")
from adbasfor.torch import BASFOR, run  # noqa: E402

NDAYS = 100
TRAINED = [Param.LUEMAX, Param.SLA, Param.BETA]


@pytest.fixture
def params(arrays) -> torch.Tensor:
    return torch.from_numpy(arrays["params"])


@pytest.fixture
def drivers(arrays) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(x) for name, x in arrays.items() if name != "params"}


@pytest.fixture
def bounds(params) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounds around the initial values of TRAINED, asymmetric so that the scaling shows."""
    values = params[TRAINED]
    return 0.5 * values, 3.0 * values


def mean_gpp(output: torch.Tensor) -> torch.Tensor:
    return output[..., Output.GPP_gCm2d].mean()


def test_trainable_parameters_and_fixed_buffer(params):
    model = BASFOR("coniferous", params, trainable=TRAINED)
    assert [(name, p.shape) for name, p in model.named_parameters()] == [("trainable", (3,))]
    assert {name: x.shape for name, x in model.state_dict().items()} == {"trainable": (3,), "fixed": (56,)}
    torch.testing.assert_close(model.trainable, params[TRAINED], rtol=0, atol=0)
    torch.testing.assert_close(model.params, params, rtol=0, atol=0)


def test_all_parameters_are_trainable_by_default(params):
    model = BASFOR("coniferous", params.numpy())
    assert model.trainable.shape == (59,)
    assert model.fixed.shape == (0,)
    torch.testing.assert_close(model.params, params, rtol=0, atol=0)


def test_forward_runs_the_model_and_its_gradient_reaches_the_trainable_parameters(params, drivers):
    model = BASFOR("coniferous", params, trainable=TRAINED)
    output = model(**drivers, ndays=NDAYS)
    mean_gpp(output).backward()

    reference = params.clone().requires_grad_()
    expected = run(reference, variant="coniferous", **drivers, ndays=NDAYS)
    mean_gpp(expected).backward()
    torch.testing.assert_close(output.detach(), expected.detach(), rtol=0, atol=0)
    torch.testing.assert_close(model.trainable.grad, reference.grad[TRAINED], rtol=0, atol=0)


def test_drivers_are_keyword_only(params, drivers):
    with pytest.raises(TypeError):
        BASFOR("coniferous", params)(*drivers.values())


def test_bounded_parameters_are_read_in_real_units(params, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    torch.testing.assert_close(model.trainable, params[TRAINED])
    torch.testing.assert_close(model.params, params)
    lower, upper = bounds
    ((name, unconstrained),) = model.named_parameters()
    assert name == "parametrizations.trainable.original"
    torch.testing.assert_close(unconstrained, torch.logit((params[TRAINED] - lower) / (upper - lower)))


def test_bounded_parameters_are_written_in_real_units(params, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    values = params[TRAINED] * 2
    with torch.no_grad():
        model.trainable = values
    torch.testing.assert_close(model.trainable, values)


def test_the_gradient_of_bounded_parameters_is_on_the_unconstrained_scale(params, drivers, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    mean_gpp(model(**drivers, ndays=NDAYS)).backward()
    unbounded = BASFOR("coniferous", params, trainable=TRAINED)
    mean_gpp(unbounded(**drivers, ndays=NDAYS)).backward()

    lower, upper = bounds
    scaled = torch.sigmoid(model.parametrizations.trainable.original.detach())
    chain = (upper - lower) * scaled * (1 - scaled)  # d value / d unconstrained
    torch.testing.assert_close(
        model.parametrizations.trainable.original.grad, unbounded.trainable.grad * chain
    )


def test_bounded_parameters_stay_within_their_bounds(params, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    with torch.no_grad():
        model.parametrizations.trainable.original += torch.tensor([-30.0, 30.0, 0.0], dtype=torch.float64)
    lower, upper = bounds
    assert (lower <= model.trainable).all() and (model.trainable <= upper).all()


def test_conversion_to_float32_and_back(params, drivers, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds).float()
    assert model.params.dtype == torch.float32
    output = model(**drivers, ndays=NDAYS)
    assert output.dtype == torch.float32
    mean_gpp(output).backward()
    assert model.parametrizations.trainable.original.grad.dtype == torch.float32
    assert model.double().params.dtype == torch.float64


def test_state_dict_round_trip(params, bounds):
    model = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    with torch.no_grad():
        model.trainable = params[TRAINED] * 1.5
    copy = BASFOR("coniferous", params, trainable=TRAINED, bounds=bounds)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy.params, model.params, rtol=0, atol=0)


def test_a_batch_of_parameter_sets_trains_each_set(params, drivers, param_sets, bounds):
    """An ensemble: each row runs on its own, and its gradient goes to its own parameters."""
    batch = torch.from_numpy(param_sets)
    lower, upper = bounds
    model = BASFOR("coniferous", batch, trainable=TRAINED, bounds=(lower * 0.9, upper))
    assert model.trainable.shape == (3, 3)
    output = model(**drivers, ndays=NDAYS)
    assert output.shape == (3, NDAYS, len(Output))
    output[..., Output.GPP_gCm2d].mean(dim=1).sum().backward()
    for row, values in enumerate(batch):
        single = BASFOR("coniferous", values, trainable=TRAINED, bounds=(lower * 0.9, upper))
        expected = single(**drivers, ndays=NDAYS)
        expected[:, Output.GPP_gCm2d].mean().backward()
        torch.testing.assert_close(output[row].detach(), expected.detach())
        torch.testing.assert_close(
            model.parametrizations.trainable.original.grad[row],
            single.parametrizations.trainable.original.grad,
        )


def test_repr(params, bounds):
    model = BASFOR("deciduous", params, trainable=TRAINED, bounds=bounds)
    assert "BASFOR(\n  variant='deciduous', trainable=3 of 59\n" in repr(model)  # ParametrizedBASFOR
    assert "Bounded()" in repr(model)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"variant": "evergreen"}, ValueError, "variant must be one of"),
        ({"params": np.ones(53)}, ValueError, r"params must have shape \(59,\) or \(batch, 59\)"),
        ({"params": np.ones(59, dtype=np.int64)}, TypeError, "params must have a floating dtype"),
        ({"params": np.full(59, np.nan)}, ValueError, r"params contains nan at index \(0,\) \(BETA\)"),
        ({"trainable": [Param.SLA, Param.SLA]}, ValueError, "trainable must not repeat a parameter"),
        ({"trainable": [59]}, ValueError, "trainable must hold positions from 0 to 58"),
        ({"trainable": [1.5]}, TypeError, "trainable must be a sequence of adbasfor.Param"),
        ({"bounds": (np.zeros(2), np.ones(2))}, ValueError, r"bounds must be \(lower, upper\) of shape"),
        ({"bounds": (np.ones(3), np.zeros(3))}, ValueError, "bounds must have lower < upper"),
        ({"bounds": (np.zeros(3), np.full(3, 1e-9))}, ValueError, "must start strictly within their bounds"),
    ],
)
def test_invalid_arguments(params, options, error, message):
    arguments = {"variant": "coniferous", "params": params, "trainable": TRAINED, **options}
    with pytest.raises(error, match=message):
        BASFOR(arguments.pop("variant"), arguments.pop("params"), **arguments)
