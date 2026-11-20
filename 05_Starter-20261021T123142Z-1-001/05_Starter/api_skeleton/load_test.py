import requests
import time
import statistics
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from collections import Counter

BASE_URL = "http://127.0.0.1:8000"
TOTAL_REQUESTS = 100

barrier = Barrier(TOTAL_REQUESTS)


def send_request(request_number):
    try:
        # Wait until all 100 workers are ready
        barrier.wait()

        start = time.perf_counter()

        response = requests.get(
            f"{BASE_URL}/v1/health",
            timeout=30
        )

        elapsed = time.perf_counter() - start

        return {
            "request": request_number,
            "status": response.status_code,
            "time": elapsed,
            "success": response.status_code == 200
        }

    except Exception as error:
        return {
            "request": request_number,
            "status": "ERROR",
            "time": 0,
            "success": False,
            "error": str(error)
        }


print("\n===== CORTEXHR LOAD TEST =====")
print("Concurrent requests:", TOTAL_REQUESTS)
print("Target:", BASE_URL)

overall_start = time.perf_counter()

with ThreadPoolExecutor(max_workers=TOTAL_REQUESTS) as executor:
    results = list(
        executor.map(send_request, range(1, TOTAL_REQUESTS + 1))
    )

total_time = time.perf_counter() - overall_start

successful = [r for r in results if r["success"]]
failed = [r for r in results if not r["success"]]

times = [r["time"] for r in successful]

print("\n===== LOAD TEST RESULTS =====")
print("Total requests:", TOTAL_REQUESTS)
print("Successful:", len(successful))
print("Failed:", len(failed))
print("Total execution time:", round(total_time, 3), "seconds")

if times:
    print("Average response time:", round(statistics.mean(times), 3), "seconds")
    print("Maximum response time:", round(max(times), 3), "seconds")
    print("Minimum response time:", round(min(times), 3), "seconds")

print("\nHTTP status codes:")
print(Counter(str(r["status"]) for r in results))

if failed:
    print("\nFailed request details:")
    for result in failed:
        print(result)

print("\n===== TEST COMPLETED =====")