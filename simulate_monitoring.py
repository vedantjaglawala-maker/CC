# simulate_monitoring.py
import requests
import time
import random

# List of API endpoints across different cloud providers (replace with your actual URLs)
api_endpoints = [
    "https://your-app-gcp.example.com",
    "https://your-app-aws.example.com",
    "https://your-app-azure.example.com",
    "https://your-app-heroku.example.com"
]

def simulate_health_checks():
    """
    Simulate continuous monitoring by hitting the /health endpoint.
    """
    while True:
        # Randomly choose an endpoint to simulate distributed monitoring
        api_url = random.choice(api_endpoints)
        try:
            response = requests.get(f"{api_url}/health", timeout=2)
            if response.ok:
                print(f"[INFO] Health OK from {api_url}")
            else:
                print(f"[WARN] Health FAIL from {api_url}: {response.status_code}")
        except Exception as e:
            print(f"[ERROR] Error contacting {api_url}: {e}")
        # Wait before sending the next request
        time.sleep(1)

def simulate_fault_injection():
    """
    Optionally simulate a fault by calling a non-existent endpoint.
    This helps validate that monitoring/traffic management reacts to failures.
    """
    fault_endpoint = random.choice(api_endpoints)
    print(f"[SIMULATION] Injecting fault on {fault_endpoint}")
    try:
        # Attempt to access a non-existent endpoint (simulate a fault)
        response = requests.get(f"{fault_endpoint}/nonexistent", timeout=2)
        print(f"[SIMULATION] Fault injection response from {fault_endpoint}: {response.status_code}")
    except Exception as e:
        print(f"[SIMULATION] Fault injection error on {fault_endpoint}: {e}")

if __name__ == "__main__":
    # Start continuous monitoring simulation in one thread (or process)
    from threading import Thread
    monitor_thread = Thread(target=simulate_health_checks, daemon=True)
    monitor_thread.start()

    # Periodically inject faults to test fault tolerance
    while True:
        simulate_fault_injection()
        time.sleep(10)  # Inject a fault every 10 seconds (adjust as needed)
