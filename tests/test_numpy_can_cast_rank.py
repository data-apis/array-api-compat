import numpy as np

from array_api_compat import numpy as xp


def test_can_cast_depends_on_dtype_not_array_rank_or_value():
    assert not xp.can_cast(np.array(1000.0, dtype=np.float64), np.float32)
    assert not xp.can_cast(np.array([1000.0], dtype=np.float64), np.float32)
    assert not xp.can_cast(np.dtype("float64"), np.float32)

    assert xp.can_cast(np.array(1000.0, dtype=np.float32), np.float64)
    assert xp.can_cast(np.array([1000.0], dtype=np.float32), np.float64)
    assert xp.can_cast(np.array(1000.0, dtype=np.float64), np.float32, casting="unsafe")
