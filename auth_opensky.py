import os
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"

def get_oauth_token() -> str:
    client_id = os.getenv("OPENSKY_CLIENT_ID")
    client_secret = os.getenv("OPENSKY_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise ValueError("Missing OPENSKY_CLIENT_ID or OPENSKY_CLIENT_SECRET in .env")

    r = requests.post(
        TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "TFG-OpenSky-Client/1.0"},
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=30
    )

    # helpful debug if something goes wrong
    if r.status_code != 200:
        print("Token status:", r.status_code)
        print("Token response:", r.text[:300])

    r.raise_for_status()
    return r.json()["access_token"]
