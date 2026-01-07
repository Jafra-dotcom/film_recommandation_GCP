import requests

# Test 1: API répond
r = requests.get("http://localhost:8081/")
print(f"✓ API: {r.json()}")

# Test 2: Recommandations fonctionnent
r = requests.get("http://localhost:8081/recommend/1")
data = r.json()
print(f"✓ Recommandations user 1: {len(data['recommendations'])} films")

# Test 3: Format correct
movie = data['recommendations'][0]
assert 'title' in movie and 'genres' in movie
print(f"✓ Format OK: {movie['title']}")
