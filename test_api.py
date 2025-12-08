import sys
sys.path.insert(0, '.')
from app import app
import json

with app.test_client() as client:
    resp = client.get('/api/analytics?state=All')
    data = resp.get_json()
    
    print('Keys in response:', list(data.keys()))
    print('\ncrimes_by_year present?', 'crimes_by_year' in data)
    print('crimes_by_year value:', data.get('crimes_by_year'))
    
    print('\ntop_states present?', 'top_states' in data)
    print('top_states value:', data.get('top_states'))
    
    print('\nvictim_gender present?', 'victim_gender' in data)
    print('victim_gender value:', data.get('victim_gender')[:3] if data.get('victim_gender') else None)
    
    print('\nweapon_usage present?', 'weapon_usage' in data)
    print('weapon_usage value:', data.get('weapon_usage')[:3] if data.get('weapon_usage') else None)
    
    print('\ncase_status present?', 'case_status' in data)
    print('case_status value:', data.get('case_status'))
