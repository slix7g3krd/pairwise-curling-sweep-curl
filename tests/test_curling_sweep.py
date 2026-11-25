import pytest
import gameplay.curling_sweep as mod

CASES = [
    ("sweep_area_integral", (1,)),
    ("curl_rate_update", (1,)),
    ("shared_trace_guard", (1,)),
    ("charge_continuous", (1,)),
    ("stone_circle_test", (1,)),
    ("rest_threshold", (1,)),
    ("load_sheet", (1,)),
    ("deliver_stone", (1,)),
    ("step_sheet", (1,)),
    ("draw_sheet", (1,)),
    ("validate_end", (1,)),
    ("metrics_curling", (1,)),
    ("audit_curling", (1,)),
    ("fallback_curling", (1,)),
    ("determinism_curling", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
