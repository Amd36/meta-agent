import sys
from tools.tool_06 import geocode_place
from tools.tool_05 import get_current_weather
from tools.tool_07 import describe_weather

def main(place):
    # Step 1: Geocode the place
    try:
        geocode_result = geocode_place(name=place, limit=1, timeout=10.0)
    except Exception as e:
        print(f"Error in geocoding place '{place}': {e}", file=sys.stderr)
        sys.exit(1)

    # Step 2: Get current weather (uses memory/location.json from geocode_place)
    try:
        weather_data = get_current_weather(timezone='auto')
    except Exception as e:
        print(f"Error in getting current weather: {e}", file=sys.stderr)
        sys.exit(1)

    # Step 3: Describe weather (uses memory/current_weather_data.json by default)
    try:
        weather_description = describe_weather(max_sentences=2)
    except Exception as e:
        print(f"Error in describing weather: {e}", file=sys.stderr)
        sys.exit(1)

    print(weather_description)
    return weather_description

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python jarvis.py <place>", file=sys.stderr)
        sys.exit(1)
    place = sys.argv[1]
    main(place)