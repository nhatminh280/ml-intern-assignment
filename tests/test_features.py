"""Spec for the feature parsers. These fail (NotImplementedError) until features.py is written."""
import pytest

from gcapp_risk import features


def test_parse_timestamp_ok():
    out = features.parse_timestamp("2026-10-04T05:24:22.173758Z")
    assert out["hour"] == 5


@pytest.mark.parametrize("bad", ["", None, "not-a-date"])
def test_parse_timestamp_bad(bad):
    with pytest.raises(ValueError):
        features.parse_timestamp(bad)


def test_parse_sensor_payload_counts_sensors():
    out = features.parse_sensor_payload('{"gyro":{"mean":1,"var":2,"n":3},"mag":{"mean":1,"var":4,"n":5}}')
    assert out["n_sensors"] == 2


def test_parse_sensor_payload_truncated_json():
    with pytest.raises(ValueError):
        features.parse_sensor_payload('{"gyro":{"mean":1,"var"')


@pytest.mark.parametrize("raw,n", [("sms;camera;wifi.state", 3), ("", 0), (None, 0)])
def test_parse_permissions_count(raw, n):
    assert features.parse_permissions(raw)["n_perm"] == n


@pytest.mark.parametrize("ua", [
    "GCApp/3.1.1 (os_c; build=stable)",
    "OS_B GCApp v4.3.6 [stable]",
    "gcapp-5.9.5-STABLE os_a",
])
def test_parse_client_ua_formats(ua):
    out = features.parse_client_ua(ua)
    assert out["ua_os"] in {"os_a", "os_b", "os_c"}
    assert out["ua_channel"] == "stable"
