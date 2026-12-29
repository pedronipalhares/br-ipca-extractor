"""
Extractor for Brazilian IPCA inflation data from IBGE
"""
import pandas as pd
import numpy as np
import requests
import logging
import sys
from pathlib import Path
from datetime import datetime
import gc
from typing import Dict, List, Optional, Tuple
import os
import urllib3
from import_utils import save_dataset, ensure_datasets_dir
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import ssl
from requests.adapters import HTTPAdapter

# Offline compatibility. `offline_io` is a top-level package at the repo root;
# we add the parent dir to sys.path so this works when run from extractors/.
# Tolerant to import failure so the extractor still runs without Offline.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Metric column -> stable series identifier suffix.
_IPCA_METRIC_SERIES = {
    "WeightedInflation":     "WEIGHTED_INFLATION",
    "Inflation":             "INFLATION",
    "Weights":               "WEIGHTS",
    "TotalWeight":           "TOTAL_WEIGHT",
    "PercentageOfCategory":  "PERCENTAGE_OF_CATEGORY",
}


def _ipca_long_frames(df: pd.DataFrame):
    """Yield (series_suffix, long_df) for each IPCA metric in the wide frame.

    long_df columns: date (month-start), value, dims (dict).
    """
    work = df.copy()
    work["date"] = pd.to_datetime(
        work["Year"].astype(str) + "-" + work["Month"].astype(str) + "-01"
    ).dt.date
    dim_cols = ["Location", "Product", "Category", "Channel"]
    work["dims"] = work[dim_cols].apply(
        lambda r: {
            "location": r["Location"],
            "product":  r["Product"],
            "category": r["Category"],
            "channel":  r["Channel"],
        },
        axis=1,
    )
    for metric_col, suffix in _IPCA_METRIC_SERIES.items():
        if metric_col not in work.columns:
            continue
        part = work[["date", metric_col, "dims"]].rename(columns={metric_col: "value"})
        part = part.dropna(subset=["value"])
        # De-dupe on (date, dims) keeping last — defensive; source should already be unique.
        part["_dims_key"] = part["dims"].map(lambda d: tuple(sorted(d.items())))
        part = part.drop_duplicates(subset=["date", "_dims_key"], keep="last")
        part = part.drop(columns=["_dims_key"])
        yield suffix, part[["date", "value", "dims"]]

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

class TLSAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        context = ssl.create_default_context()
        context.check_hostname=True
        context.verify_mode = ssl.CERT_REQUIRED
        kwargs['ssl_context'] = context
        return super(TLSAdapter, self).init_poolmanager(*args, **kwargs)

class BrazilIPCAExtractor:
    """Extractor for Brazilian IPCA inflation data from IBGE"""
    
    def __init__(self):
        """Initialize the extractor"""
        self.base_url = 'https://apisidra.ibge.gov.br/values'
        self.filename = 'BR_IPCA.csv'
        self.session = requests.Session()
        self.session.mount('https://', TLSAdapter())
        
        # Define API endpoints for different periods
        self.endpoints = {
            '2020_present': {
                'ipca': '/t/7060/n1/all/n7/all/v/63/p/all/c315/7169,7173,7175,7176,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7339,7341,7347,7355,7359,7373,7378,7385,7396,7397,7434,7435,7440,7443,12222,12304,12305,12379,12393,12394,47617,47619,47620,47621,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%202',
                'weights': '/t/7060/n1/all/n7/all/v/66/p/all/c315/7169,7173,7175,7176,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7339,7341,7347,7355,7359,7373,7378,7385,7396,7397,7434,7435,7440,7443,12222,12304,12305,12379,12393,12394,47617,47619,47620,47621,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%204'
            },
            '2012_2019': {
                'ipca': '/t/1419/n1/all/n7/all/v/63/p/all/c315/7169,7173,7175,7176,7177,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7339,7341,7347,7355,7359,7373,7378,7385,7396,7397,7434,7435,7440,7443,12222,12304,12305,12379,12380,12393,12394,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%202',
                'weights': '/t/1419/n1/all/n7/all/v/66/p/all/c315/7169,7173,7175,7176,7177,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7339,7341,7347,7355,7359,7373,7378,7385,7396,7397,7434,7435,7440,7443,12222,12304,12305,12379,12380,12393,12394,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%204'
            },
            '2006_2011': {
                'ipca': '/t/2938/n1/all/n7/all/v/63/p/all/c315/7169,7173,7175,7176,7177,7180,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7338,7339,7341,7346,7348,7355,7357,7359,7361,7373,7378,7385,7396,7397,7434,7435,7440,7441,7443,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%202',
                'weights': '/t/2938/n1/all/n7/all/v/66/p/all/c315/7169,7173,7175,7176,7177,7180,7187,7220,7221,7287,7291,7292,7293,7294,7295,7300,7302,7336,7338,7339,7341,7346,7348,7355,7357,7359,7361,7373,7378,7385,7396,7397,7434,7435,7440,7441,7443,107608,107617,107618,107619,107621,107624,107630,107633/d/v63%204'
            }
        }
        
        # Load grouping files
        try:
            self.location_bg = pd.read_excel('groupings/Location_BG.xlsx')
            self.product_bg = pd.read_excel('groupings/Product_BG.xlsx')
            
            # Print column names for debugging
            logger.info(f"Location_BG columns: {self.location_bg.columns.tolist()}")
            logger.info(f"Product_BG columns: {self.product_bg.columns.tolist()}")
            
            # Rename columns to match our format
            self.location_bg = self.location_bg.rename(columns={
                'Location_code': 'Location_Code',
                'location_code': 'Location_Code'
            })
            self.product_bg = self.product_bg.rename(columns={
                'Product_code': 'Product_Code',
                'product_code': 'Product_Code'
            })
            
            # Convert codes to integers
            self.location_bg['Location_Code'] = self.location_bg['Location_Code'].astype(int)
            self.product_bg['Product_Code'] = self.product_bg['Product_Code'].astype(int)
            
        except Exception as e:
            logger.error(f"Error loading grouping files: {str(e)}")
            raise
    
    def _fetch_endpoint(self, period: str, endpoint_type: str) -> Tuple[str, pd.DataFrame]:
        """Fetch data from a single endpoint"""
        try:
            url = self.base_url + self.endpoints[period][endpoint_type]
            response = self.session.get(url, timeout=(30, 120))
            response.raise_for_status()
            df = pd.DataFrame(response.json())
            return period, df
        except Exception as e:
            logger.error(f"Error fetching {endpoint_type} data for period {period}: {str(e)}")
            raise
    
    def _fetch_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch data from IBGE API using parallel processing"""
        try:
            logger.info("Fetching IPCA data from IBGE")
            
            ipca_data = {}
            weights_data = {}
            
            # Create a list of tasks for parallel execution
            tasks = []
            for period in self.endpoints.keys():
                tasks.append((period, 'ipca'))
                tasks.append((period, 'weights'))
            
            # Execute tasks in parallel
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = {executor.submit(self._fetch_endpoint, period, endpoint_type): (period, endpoint_type) 
                          for period, endpoint_type in tasks}
                
                for future in as_completed(futures):
                    period, endpoint_type = futures[future]
                    try:
                        _, df = future.result()
                        if endpoint_type == 'ipca':
                            ipca_data[period] = df
                        else:
                            weights_data[period] = df
                        logger.info(f"Fetched {endpoint_type} data for period {period}")
                    except Exception as e:
                        logger.error(f"Error processing {endpoint_type} data for period {period}: {str(e)}")
            
            # Combine data from all periods
            ipca_df = pd.concat(ipca_data.values(), ignore_index=True)
            weights_df = pd.concat(weights_data.values(), ignore_index=True)
            
            return {
                'ipca': ipca_df,
                'weights': weights_df
            }
            
        except Exception as e:
            logger.error(f"Error fetching data from IBGE: {str(e)}")
            raise
    
    def _process_data(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Process the fetched data"""
        try:
            logger.info("Processing IPCA data")
            
            # Clean IPCA data
            ipca_df = data['ipca'].copy()
            
            # Remove header row and any rows with non-numeric codes
            ipca_df = ipca_df[ipca_df['D1C'].str.isnumeric()]
            ipca_df = ipca_df[['D1C', 'D3C', 'D4C', 'V']]
            ipca_df['Year'] = ipca_df.D3C.str[:4]
            ipca_df['Month'] = ipca_df.D3C.str[-2:]
            ipca_df = ipca_df.drop('D3C', axis=1)
            ipca_df.columns = ['Location_Code', 'Product_Code', 'Inflation', 'Year', 'Month']
            
            # Clean weights data
            weights_df = data['weights'].copy()
            
            # Remove header row and any rows with non-numeric codes
            weights_df = weights_df[weights_df['D1C'].str.isnumeric()]
            weights_df = weights_df[['D1C', 'D3C', 'D4C', 'V']]
            weights_df['Year'] = weights_df.D3C.str[:4]
            weights_df['Month'] = weights_df.D3C.str[-2:]
            weights_df = weights_df.drop('D3C', axis=1)
            weights_df.columns = ['Location_Code', 'Product_Code', 'Weights', 'Year', 'Month']
            
            # Convert codes to integers
            ipca_df['Location_Code'] = ipca_df['Location_Code'].astype(int)
            ipca_df['Product_Code'] = ipca_df['Product_Code'].astype(int)
            weights_df['Location_Code'] = weights_df['Location_Code'].astype(int)
            weights_df['Product_Code'] = weights_df['Product_Code'].astype(int)
            
            # Merge IPCA and weights data
            df = pd.merge(ipca_df, weights_df, on=['Location_Code', 'Product_Code', 'Year', 'Month'])
            
            # Clean values
            df = df.replace('-', np.nan)
            df = df.replace('...', np.nan)
            df = df.dropna(how='any')
            
            # Convert values to float
            df['Weights'] = df['Weights'].astype(float)
            df['Inflation'] = df['Inflation'].astype(float)
            
            # Merge with location and product data
            df = pd.merge(df, self.location_bg, on='Location_Code')
            df = pd.merge(df, self.product_bg, on='Product_Code')
            
            # Calculate total weights by category
            tw = df[['Year', 'Month', 'Location', 'Category', 'Weights']]
            tw = pd.pivot_table(tw, index=['Year', 'Month', 'Location', 'Category'], aggfunc='sum')
            tw = tw.reset_index()
            tw.columns = ['Year', 'Month', 'Location', 'Category', 'TotalWeight']
            
            # Calculate weighted inflation
            df = pd.merge(df, tw, on=['Year', 'Month', 'Location', 'Category'])
            df['PercentageOfCategory'] = df['Weights'] / df['TotalWeight']
            df['WeightedInflation'] = df['PercentageOfCategory'] * df['Inflation']
            
            # Select and order columns
            df = df[[
                'Year', 'Month', 'Location', 'Product', 'Category', 'Channel',
                'Weights', 'TotalWeight', 'PercentageOfCategory', 'Inflation', 'WeightedInflation'
            ]]
            
            return df
            
        except Exception as e:
            logger.error(f"Error processing data: {str(e)}")
            raise
    
    def _save_data(self, df: pd.DataFrame) -> None:
        """Save the processed data to CSV"""
        try:
            output_path = save_dataset(df, self.filename, index=False)
            logger.info(f"Data saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
            raise

    def _save_inflation_sidecar(self, df: pd.DataFrame) -> None:
        """Bloomberg-shape sidecar (replaces BZPIIPCY Index pull): headline
        IPCA YoY % for Brasil, end-of-month dated. Chains 12 monthly
        Inflation prints into a YoY rate."""
        try:
            head = df[(df['Location'] == 'Brasil') & (df['Product'] == 'IPCA')].copy()
            if head.empty:
                logger.warning('IPCA sidecar: no Brasil/IPCA rows; skipping.')
                return
            head = head.sort_values(['Year', 'Month']).drop_duplicates(['Year', 'Month'])
            mom = pd.to_numeric(head['Inflation'], errors='coerce') / 100.0
            yoy = ((1.0 + mom).rolling(12).apply(lambda s: s.prod(), raw=True) - 1.0) * 100.0
            out = pd.DataFrame({
                'DATE': pd.to_datetime(
                    head['Year'].astype(str) + '-' + head['Month'].astype(str) + '-01'
                ) + pd.offsets.MonthEnd(0),
                'BR_INFLATION': yoy.round(2),
            }).dropna(subset=['BR_INFLATION'])
            out['DATE'] = out['DATE'].dt.strftime('%Y-%m-%d')
            save_dataset(out, 'BR_INFLATION.csv', index=False)
            logger.info(f"Saved BR_INFLATION.csv ({len(out)} rows)")
        except Exception as e:
            logger.error(f"Error writing BR_INFLATION sidecar: {e}")
    
    def extract(self) -> pd.DataFrame:
        """Main method to extract and process data"""
        try:
            logger.info("Starting Brazilian IPCA data extraction")
            
            # Fetch data
            data = self._fetch_data()
            
            # Process data
            df = self._process_data(data)
            
            # Save data
            self._save_data(df)
            self._save_inflation_sidecar(df)
            
            logger.info(f"Successfully extracted data from {df.Year.min()}-{df.Month.min()} to {df.Year.max()}-{df.Month.max()}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to extract Brazilian IPCA data: {str(e)}")
            raise

def run():
    """Entry point for the extractor"""
    with track_run("br_ipca") as stats:
        start_time = datetime.now()
        logger.info(f"Starting extraction at {start_time}")

        extractor = BrazilIPCAExtractor()
        df = extractor.extract()

        # Prepare one compatibility record per metric column, with dimensions
        # carrying location/product/category/channel.
        for suffix, part in _ipca_long_frames(df):
            series_id = f"BR_IPCA_{suffix}"
            result = record_series(part, series_id=series_id, run_id=stats["run_id"], record_event=False)
            stats["rows_written"] += result.rows_written
            stats["rows_added"]   += result.rows_added
            stats["rows_revised"] += result.rows_revised
            logger.info(
                f"{series_id}: wrote {result.rows_written}, "
                f"added {result.rows_added}, revised {result.rows_revised}"
            )

        min_year = df.Year.min()
        min_month = df.Month.min()
        max_year = df.Year.max()
        max_month = df.Month.max()
        total_locations = df['Location'].nunique()
        total_products = df['Product'].nunique()

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        logger.info(f"Data range: {min_year}-{min_month} to {max_year}-{max_month}")
        logger.info(f"Total locations: {total_locations}")
        logger.info(f"Total products: {total_products}")
        logger.info(f"Total execution time: {duration:.2f} seconds")

        return df

if __name__ == '__main__':
    run()
