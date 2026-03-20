import requests

def test_proxy():
    print("Testing connection...")
    proxies = {
        "http": None,
        "https": None
    }
    try:
        response = requests.get("https://www.baidu.com", proxies=proxies, timeout=5)
        print("Status Code:", response.status_code)
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    test_proxy()
