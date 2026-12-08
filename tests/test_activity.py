import pytest

from bench.activity import Activity, cpu_usage, gpu_utilization


def test_process_cpu_is_normalized_to_all_cores_and_averaged_by_time():
    samples = [(0, 2.0), (1, 3.0), (3, 7.0)]
    assert cpu_usage(samples, 4) == pytest.approx((100 * 5 / 12, 50.0))


def test_missing_device_utilization_stays_unknown():
    assert gpu_utilization('"Device Utilization %"=17\n"In use system memory"=201') == 17
    assert gpu_utilization('"Renderer Utilization %"=4') is None


def test_stream_cpu_and_gpu_use_the_inference_window(monkeypatch):
    monkeypatch.setattr("bench.activity.psutil.cpu_count", lambda **_: 4)
    sample = Activity()
    sample.wall_to_perf = -100
    sample.cpu_samples = [(0, 0), (1, 4), (2, 4.5), (3, 5), (4, 6)]
    sample.gpu_samples = [(0, 80), (1, 70), (2, 10), (3, 0), (4, 5)]
    sample.memory_samples = [42, 7]

    result = sample.metrics(since_wall=102)

    assert result["cpu_avg_percent"] == pytest.approx(18.75)
    assert result["cpu_peak_percent"] == pytest.approx(25)
    assert result["gpu_util_avg_percent"] == pytest.approx(5)
    assert result["gpu_util_peak_percent"] == 10
    assert result["gpu_peak_bytes"] == 42
