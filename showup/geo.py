"""Locations. Zip code points come from the U.S. Census Bureau 2026 Gazetteer, ZIP Code Tabulation Areas (internal points, observed).
The demo clinic's patient towns are San Luis Valley, Colorado."""
import math, os
import pandas as pd
_Z = pd.read_csv(os.path.join(os.path.dirname(__file__), 'zcta_2026.csv.gz'), dtype={'zip': str}).set_index('zip')
ZCTA_COUNT = len(_Z)
def zip_point(z):
    """(lat, lon) of a zip code's Census internal point, or None if unknown."""
    z = str(z).strip()[:5].zfill(5)
    return (float(_Z.at[z, 'lat']), float(_Z.at[z, 'lon'])) if z in _Z.index else None
CLINIC = dict(name='Valley Regional Clinic (demo)', zip='81101', lat=37.469, lon=-105.870)
_TOWNS = {  # zip: (town, approx lat, approx lon, share of patients); coordinates replaced by Census points below
 '81101':('Alamosa',37.469,-105.870,.38),'81144':('Monte Vista',37.579,-106.148,.13),'81132':('Del Norte',37.679,-106.353,.07),
 '81125':('Center',37.753,-106.109,.07),'81140':('La Jara',37.275,-105.960,.06),'81120':('Antonito',37.079,-106.009,.05),
 '81152':('San Luis',37.201,-105.424,.05),'81149':('Saguache',38.088,-106.142,.04),'81133':('Fort Garland',37.430,-105.434,.04),
 '81130':('Creede',37.851,-106.926,.03),'81123':('Blanca',37.437,-105.512,.03),'81136':('Hooper',37.745,-105.878,.02),
 '81141':('Manassa',37.174,-105.937,.02),'81151':('Sanford',37.259,-105.902,.01)}
ZIPS = {k: (v[0], *(zip_point(k) or v[1:3]), v[3]) for k, v in _TOWNS.items()}

def road_miles(lat,lon,c=CLINIC):
    R=3958.8; p1,p2=math.radians(lat),math.radians(c['lat']); dp=p2-p1; dl=math.radians(c['lon']-lon)
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 1.25*2*R*math.asin(math.sqrt(a))   # 1.25 = typical road/straight-line ratio (assumption)
