import sys
sys.path.append(r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic")

from fastapi.testclient import TestClient
from src.app import app

# Create test client
client = TestClient(app)

def test_api():
    print("Testing /health endpoint...")
    with client as c:
        health_resp = c.get("/health")
        print("Health check response:", health_resp.status_code, health_resp.json())
        assert health_resp.status_code == 200
        
        print("\nTesting /predict endpoint with a sample batch...")
        sample_payload = [
            {
                "geohash": "qp02z1",
                "day": 49,
                "timestamp": "2:15",
                "RoadType": "Residential",
                "NumberofLanes": 2,
                "LargeVehicles": "Not Allowed",
                "Landmarks": "Yes",
                "Temperature": 24.5,
                "Weather": "Sunny"
            },
            {
                "geohash": "qp08bj",
                "day": 49,
                "timestamp": "3:30",
                "RoadType": "Street",
                "NumberofLanes": 1,
                "LargeVehicles": "Allowed",
                "Landmarks": "No",
                "Temperature": 18.0,
                "Weather": "Rainy"
            }
        ]
        
        predict_resp = c.post("/predict", json=sample_payload)
        print("Prediction response status:", predict_resp.status_code)
        if predict_resp.status_code == 200:
            print("Predictions output:")
            for p in predict_resp.json():
                print(f"  Index: {p['Index']} -> Predicted Demand: {p['demand']:.5f}")
        else:
            print("Error details:", predict_resp.json())
            
        assert predict_resp.status_code == 200
        print("\nAPI Integration Test Passed Successfully!")

if __name__ == "__main__":
    test_api()
