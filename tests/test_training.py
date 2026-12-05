import pandas as pd

from src.train import engineer_features, metrics_at_threshold, select_threshold


def test_target_mapping_and_waiting_days():
    frame = pd.DataFrame({
        "ScheduledDay": ["2016-05-01T08:00:00Z"],
        "AppointmentDay": ["2016-05-03T08:00:00Z"],
        "Age": [30],
        "Handcap": [3],
        "No-show": ["Yes"],
    })
    result = engineer_features(frame)
    assert result["WaitingDays"].iloc[0] == 2
    assert result["NoShow"].iloc[0] == 1
    assert result["Handcap"].iloc[0] == 2


def test_threshold_and_metrics():
    probabilities = [0.1, 0.4, 0.7, 0.9]
    labels = [0, 1, 1, 0]
    threshold, f1 = select_threshold(labels, probabilities)
    metrics = metrics_at_threshold(labels, probabilities, threshold)
    assert 0 <= threshold <= 1
    assert 0 <= f1 <= 1
    assert set(metrics["confusion_matrix"][0]) <= {0, 1}
