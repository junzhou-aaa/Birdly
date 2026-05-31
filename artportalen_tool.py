import os
import requests
from datetime import datetime, timedelta
from typing import Any, Dict, List
from dotenv import load_dotenv

# --- Configuration ---
# Securely load the API key from environment variables
load_dotenv()
API_KEY = os.getenv("ARTPORTALEN_API_KEY")
BASE_URL = "https://api.artdatabanken.se/species-observation-system/v1/Observations/TaxonAggregation"

# English common names mapped to scientific names used by Artportalen.
ENGLISH_TO_LATIN = {
"Eurasian Blue Tit": "Cyanistes caeruleus",  
    "Willow Tit": "Poecile montanus",            
    "Stock Dove": "Columba oenas",               
    "Great Tit": "Parus major",                  
    "Common Redshank": "Tringa totanus",         
    "Garden Warbler": "Sylvia borin",            
    "Greater Whitethroat": "Curruca communis",   
    "Common Blackbird": "Turdus merula",         
    "Common Chaffinch": "Fringilla coelebs",     
    "Red-breasted Flycatcher": "Ficedula parva", 
    "Northern Goshawk": "Accipiter gentilis",    
    "Wood Warbler": "Phylloscopus sibilatrix",   
    "Eurasian Robin": "Erithacus rubecula",      # 知更鸟
    "Eurasian Wren": "Troglodytes troglodytes",  # 鹪鹩
    "Eurasian Jay": "Garrulus glandarius",       # 松鸦
    "Common Starling": "Sturnus vulgaris",       # 紫翅椋鸟
    "House Sparrow": "Passer domesticus",        # 家麻雀
    "Eurasian Magpie": "Pica pica",              # 喜鹊
    "Hooded Crow": "Corvus cornix",              # 冠乌鸦
    "Common Wood Pigeon": "Columba palumbus",    # 斑尾林鸽 (另一种)
    "European Goldfinch": "Carduelis carduelis", # 红额金翅雀
    "European Greenfinch": "Chloris chloris"     # 绿翅雀
}

def get_bounding_box(lat: float, lon: float, radius_km: float = 10.0) -> Dict[str, float]:
    """
    Calculates an approximate square bounding box based on given coordinates.
    Calibrated for south-central Sweden (e.g., Stockholm/Huddinge around latitude 59°).
    """
    # 1 degree of latitude is approximately 111 km
    lat_delta = radius_km / 111.0
    # At latitude 59°, 1 degree of longitude is approximately 57 km (111 * cos(59°))
    lon_delta = radius_km / 57.0 
    
    return {
        "top": round(lat + lat_delta, 4),
        "bottom": round(lat - lat_delta, 4),
        "left": round(lon - lon_delta, 4),
        "right": round(lon + lon_delta, 4)
    }


def verify_birds_in_artportalen(birdnet_predictions: List[Dict[str, Any]], lat: float, lon: float, days_back: int = 30):
    """
    Takes BirdNET predictions and queries Artportalen to verify recent real-world 
    observation counts for these specific birds in the local area.
    """
    if not API_KEY:
        print("⚠️ API Key is missing! Please set the ARTPORTALEN_API_KEY environment variable.")
        return None

    # 1. Convert predicted bird names to a list of Taxon IDs
    target_taxon_ids = []
    taxon_id_to_name: Dict[int, str] = {}
    for item in birdnet_predictions:
        # compatible with both the original birdnet_results format and a simple list of names
        raw_name = ""
        if isinstance(item, str):
            raw_name = item 
        elif isinstance(item, dict):
            raw_name = item.get("scientific_name") or item.get("common_name", "")
            
        if not raw_name:
            continue
            
        search_name = ENGLISH_TO_LATIN.get(raw_name, raw_name)
        print(f"  - Translation: {raw_name} -> {search_name}")

        taxon_id = get_taxon_id_from_dyntaxa(search_name)
        if taxon_id:
            target_taxon_ids.append(taxon_id)
            taxon_id_to_name[taxon_id] = raw_name
            print(f"  - Dyntaxa Hit: {search_name} -> {taxon_id}")
        else:
            print(f"  - Dyntaxa Miss: {search_name}")

    # ------------------------------------------

    # 2. Calculate time and spatial boundaries
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    bbox = get_bounding_box(lat, lon, radius_km=10.0)

    # 3. Construct the request Payload
    payload = {
        "taxon": {
            "ids": target_taxon_ids  # <--- Core logic: Only query these specific suspects!
        },
        "spatial": {
            "boundingBox": bbox
        },
        "date": {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d")
        }
    }

    # 4. Construct request parameters (URL query parameters)
    params = {
        "skip": 0,
        "take": 30,
        "validateSearchFilter": "true" # Strict validation to prevent false/unfiltered data
    }

    headers = {
        "Ocp-Apim-Subscription-Key": API_KEY,
        "Content-Type": "application/json"
    }

    # 5. Send the request
    try:
        response = requests.post(BASE_URL, headers=headers, params=params, json=payload)
        response.raise_for_status() # Raise an exception for bad status codes
        
        data = response.json()
        records = data.get("records", [])

        # Attach the matched scientific name to each record for score fusion later
        for record in records:
            taxon_id = record.get("taxonId")
            if taxon_id in taxon_id_to_name:
                record["matched_scientific_name"] = taxon_id_to_name[taxon_id]

        return records
        
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(e.response.text)
        return None


# --- Taxon name mapping ---

# Dyntaxa Taxon Service API connection details
TAXON_SERVICE_URL = "https://api.artdatabanken.se/taxonservice/v1/taxa/names"

def get_taxon_id_from_dyntaxa(scientific_name: str) -> int:
    """
    Queries Dyntaxa Taxon Service to find the TaxonId for a given scientific name.
    Expects BirdNET scientific names (e.g., 'Parus major').
    """
    api_key = os.getenv("Taxon_API_KEY")
    if not api_key:
        print("⚠️ API Key is missing!")
        return None

    headers = {
        "Ocp-Apim-Subscription-Key": api_key
    }
    
    # construct query parameters to search for the exact scientific name, and filter for valid taxa
    params = {
        "searchString": scientific_name,
        "searchFields": "Scientific", 
        "isOkForObservationSystems": "Yes",
        "culture": "sv_SE",
        "page": 1,
        "pageSize": 10
    }
    
    try:
        response = requests.get(TAXON_SERVICE_URL, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        
        records = data.get("data", [])
        if not records:
            print(f"⚠️ No Dyntaxa records found for '{scientific_name}'.")
            return None
            
        # seek Species level match first (to avoid getting subspecies or varieties)
        for record in records:
            taxon_info = record.get("taxonInformation", {})
            category = record.get("category", {}).get("value")
            if category == "Species" and taxon_info.get("recommendedScientificName") == scientific_name:
                return taxon_info.get("taxonId")
        
        # in case there's no exact Species match, fallback to the first record's TaxonId (less ideal but better than nothing)
        first_id = records[0].get("taxonInformation", {}).get("taxonId")
        return first_id
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Dyntaxa API Request failed for '{scientific_name}': {e}")
        return None

# --- Test Execution ---
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    test_bird = "Parus major"
    print(f"Searching TaxonId for: {test_bird}...")
    
    taxon_id = get_taxon_id_from_dyntaxa(test_bird)
    print(f"✅ Success! TaxonId for {test_bird} is: {taxon_id}")

    # Rough coordinates for Huddinge
    my_lat = 59.23
    my_lon = 17.98
    
    results = verify_birds_in_artportalen([test_bird], my_lat, my_lon)
    
    if results:
        print("\n📊 Real-world Observation Stats (Sorted by Count):")
        for record in results:
            tid = record["taxonId"]
            count = record["observationCount"]
            print(f"- TaxonId {tid}: Observed {count} times locally in the past month")


