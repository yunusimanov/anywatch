from __future__ import annotations

from anywatch.alarms import Alarm, AlarmLog


def test_alarm_to_dict() -> None:
    alarm = Alarm("src", 10, 25.0, 20.0, "message")
    data = alarm.to_dict()
    assert data["severity"] == "warning"
    assert data["timestamp"].endswith("+00:00")


def test_alarm_log_callbacks() -> None:
    received: list[Alarm] = []
    log = AlarmLog()
    log.subscribe(received.append)
    log.extend([Alarm("a", 1, 30.0, 20.0, "m1"), Alarm("b", 2, 40.0, 20.0, "m2")])
    assert len(log) == 2
    assert [a.source for a in received] == ["a", "b"]
    assert [a.source for a in log] == ["a", "b"]
    assert log.alarms[0].time == 1
    assert log.to_list()[1]["message"] == "m2"
