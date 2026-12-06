import requests
import json

base_url = "http://127.0.0.1:8000"

def test_predict():
    payload = {
        "subset": "FD001",
        "engine_id": 1,
        "split": "test",
        "traj_scenario": "Normal Corridor",
        "recog_view": "Clear Apron View",
        "m4_inputs": {
            "maintenance_backlog": 50.0,
            "technician_availability": 0.5,
            "spare_parts_stock": 0.5,
            "weather_severity": 5.0,
            "schedule_pressure": 0.5,
            "fleet_utilization": 0.5
        },
        "enabled": {"m1": True, "m2": True, "m3": True, "m4": True}
    }
    try:
        response = requests.post(f"{base_url}/api/predict", json=payload)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print(json.dumps(response.json(), indent=2))
        else:
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    test_predict()
