# READER GUIDE: Comments explain the scientific purpose and the Python workflow.
# Lines beginning with # are explanatory notes and are not executed.
# This module is part of HydroForecast; see README.md for setup and module relationships.

"""Retrieve daily hydrological data and aggregate it into monthly observations."""
# Work with dated observations and tables.
import pandas as pd
# Retrieve information from remote web services.
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def retry_get(url, **kwargs):
    """Retry transient failures for read-only HTTP requests, not invalid input."""
    policy = Retry(total=2, connect=2, read=2, status=2, backoff_factor=1,
                   status_forcelist=(429, 500, 502, 503, 504),
                   allowed_methods=frozenset({'GET'}), respect_retry_after_header=True)
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=policy))
        return session.get(url, **kwargs)


def monthly(daily):
    # Missing months remain missing rather than silently becoming zero.
    # Make an independent copy so cleaning does not alter the caller's data.
    daily = daily.copy()
    # Convert timestamps to a common UTC time basis, then remove timezone metadata.
    daily.index = pd.to_datetime(daily.index, utc=True).tz_convert(None)
    # Group daily records by calendar month and compute their mean, not their total.
    return daily.sort_index().resample('MS').mean().rename('observed')


from usgs_api import usgs_daily, station_metadata, nearby_stations


def usgs(site, start, end, api_key=None):
    """Compatibility wrapper for monthly USGS daily mean discharge."""
    daily, _ = usgs_daily(site, start, end, api_key)
    return monthly(daily)


def gldas_daily(lat, lon, start, end, credentials, project, original=False):
    """Read GLDAS daily runoff flux at a point using Earth Engine.

    Qs_tavg is a flux in kg/m²/s. Multiplication by 86400 converts
    it to daily water-equivalent depth in mm/day. Original mode retains
    the raw flux used by the notebook, with its correct physical label.
    """
    # Load the Earth Engine client only when NASA data are requested.
    import ee
    # JSON converts the credential dictionary to the format accepted by Earth Engine.
    import json
    # Authenticate using the private service account supplied by the application; never publish its
    # key.
    creds = ee.ServiceAccountCredentials(credentials['client_email'], key_data=json.dumps(dict(credentials)))
    # Connect to Earth Engine using the registered Cloud project.
    ee.Initialize(creds, project=project)
    # Earth Engine expects longitude first, then latitude, unlike many map widgets.
    point = ee.Geometry.Point([lon, lat])
    # Select daily GLDAS runoff images and the Qs_tavg band; the end date is exclusive, so add one
    # day.
    collection = ee.ImageCollection('NASA/GLDAS/V022/CLSM/G025/DA1D').filterDate(str(start), str(pd.Timestamp(end).date()+pd.Timedelta(days=1))).select('Qs_tavg')
    # Define a server-side operation that extracts one daily runoff value at the selected point.
    def extract(image):
        # Sample the runoff band at approximately 27.83 km scale, consistent with the coarse GLDAS grid.
        value = image.reduceRegion(ee.Reducer.mean(), point, 27830).get('Qs_tavg')
        # Attach the date and extracted value as properties for later retrieval.
        return image.set('day', image.date().format('YYYY-MM-dd')).set('runoff', value)
    # Retrieve one year at a time to keep server responses manageable.
    # Prepare an empty list to collect the annual batches of daily observations.
    rows = []
    # Process one calendar year per request to limit response size.
    for year in range(start.year, end.year+1):
        # Restrict the image collection to the current year and apply the extraction to each image.
        subset = collection.filterDate(f'{year}-01-01', f'{year+1}-01-01').map(extract)
        # Transfer the date/value pairs from Earth Engine to Python and append them to the list.
        rows.extend(subset.reduceColumns(ee.Reducer.toList(2), ['day','runoff']).get('list').getInfo())
    # Stop rather than attempting to forecast an empty dataset.
    if not rows:
        raise ValueError('No GLDAS land runoff data are available for this location and period. Select a valid land location or another historical period.')
    # Build a two-column table from the downloaded records.
    frame = pd.DataFrame(rows, columns=['date','value'])
    # Convert flux to mm/day by multiplying by 86400 seconds/day unless original mode is selected;
    # then average by month.
    return pd.Series(pd.to_numeric(frame.value, errors='coerce').to_numpy()*(1 if original else 86400), index=pd.to_datetime(frame.date), name='observed')



def gldas(lat, lon, start, end, credentials, project, original=False):
    """Compatibility wrapper for monthly GLDAS runoff."""
    return monthly(gldas_daily(lat, lon, start, end, credentials, project, original))
