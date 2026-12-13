"""
industry_universe.py — the 44 industries of the Leading / Laggards lists, mapped onto the scan universe
=========================================================================================================
8.22.0 (13 Dec 2026, Fabio): "if a new industry pops up as a leader but has no stocks on a setup, I still want to scan
them". The industry lists are built from 44 industry ETFs (StockScanner/industry.py, INDUSTRY_MAP); the nightly job
keeps only each ETF's top-10 holdings. A stock of the scan universe belongs to an industry when
  (a) it is one of the ETF's top-10 holdings (industry_holdings.csv), or
  (b) its own industry in the scan (the `industry` column: NASDAQ or Yahoo wording, both appear) is one of the names
      mapped to that industry below.
Thematic ETFs with no matching stock industry (Cybersecurity, Cloud Computing, Uranium, Nuclear, Lithium & Batteries,
Natural Gas) use (a) only. A stock can sit in more than one industry (e.g. Airlines is also in Transportation).
The broad NASDAQ group "Real Estate Investment Trusts" carries no REIT type, so those names reach a REIT industry only
through (a). Descriptive: a map for browsing, not a classification used by any tested rule.
"""
import pandas as pd

# ETF -> stock-level industry names (exact, as they appear in scan_results.csv `industry`; compared after strip())
STOCK_INDUSTRIES = {
    'SMH': ['Semiconductors', 'Semiconductor Equipment & Materials', 'Semiconductor Materials & Equipment'],
    'IGV': ['Computer Software: Prepackaged Software', 'Computer Software: Programming Data Processing',
            'Software - Application', 'Software - Infrastructure', 'Application Software', 'Systems Software'],
    'CIBR': [],
    'SKYY': [],
    'FDN': ['Internet Content & Information', 'Internet Services & Infrastructure', 'Interactive Media & Services'],
    'XTL': ['Telecommunications Equipment', 'Telecom Services', 'Integrated Telecommunication Services',
            'Wireless Telecommunication Services', 'Communication Equipment', 'Communications Equipment',
            'Computer Communications Equipment', 'Cable & Satellite', 'Cable & Other Pay Television Services',
            'Radio And Television Broadcasting And Communications Equipment'],
    'ESPO': ['Electronic Gaming & Multimedia', 'Interactive Home Entertainment'],
    'XRT': ['Apparel Retail', 'Clothing/Shoe/Accessory Stores', 'Department Stores', 'Department/Specialty Retail Stores',
            'Discount Stores', 'Other Specialty Stores', 'Other Specialty Retail', 'Specialty Retail',
            'Home Improvement Retail', 'Homefurnishing Retail', 'Automotive Retail', 'Auto & Home Supply Stores',
            'Computer & Electronics Retail', 'Consumer Staples Merchandise Retail', 'Food Retail', 'Food Chains',
            'Broadline Retail', 'Retail-Auto Dealers and Gas Stations', 'Auto & Truck Dealerships',
            'RETAIL: Building Materials'],
    'IBUY': ['Internet Retail', 'Catalog/Specialty Distribution'],
    'ITB': ['Homebuilding', 'Residential Construction', 'Building Products', 'Building Products & Equipment',
            'Building Materials', 'Home Improvement Retail'],
    'PEJ': ['Leisure', 'Entertainment', 'Movies & Entertainment', 'Movies/Entertainment', 'Hotels/Resorts',
            'Hotels, Resorts & Cruise Lines', 'Resorts & Casinos', 'Casinos & Gaming', 'Restaurants', 'Travel Services',
            'Lodging', 'Services-Misc. Amusement & Recreation'],
    'CARZ': ['Auto Manufacturers', 'Auto Manufacturing', 'Automobile Manufacturers', 'Motor Vehicles', 'Auto Parts',
             'Auto Parts:O.E.M.', 'Automotive Parts & Equipment'],
    'PBJ': ['Packaged Foods', 'Packaged Foods & Meats', 'Meat/Poultry/Fish', 'Beverages (Production/Distribution)',
            'Beverages - Brewers', 'Beverages - Non-Alcoholic', 'Beverages - Wineries & Distilleries',
            'Soft Drinks & Non-alcoholic Beverages', 'Distillers & Vintners', 'Food Distribution', 'Food Distributors',
            'Farming/Seeds/Milling', 'Agricultural Products & Services'],
    'XOP': ['Oil & Gas E&P', 'Oil & Gas Exploration & Production', 'Oil & Gas Production', 'Integrated Oil & Gas',
            'Integrated oil Companies', 'Oil & Gas Integrated'],
    'OIH': ['Oil & Gas Equipment & Services', 'Oilfield Services/Equipment', 'Oil & Gas Drilling',
            'Oil and Gas Field Machinery'],
    'CRAK': ['Oil & Gas Refining & Marketing'],
    'AMLP': ['Oil & Gas Midstream', 'Oil & Gas Storage & Transportation', 'Oil/Gas Transmission'],
    'FCG': [],
    'URA': [],
    'KBE': ['Major Banks', 'Diversified Banks', 'Banks', 'Commercial Banks', 'Savings Institutions', 'Banks - Regional',
            'Regional Banks'],
    'KRE': ['Banks - Regional', 'Regional Banks', 'Savings Institutions', 'Commercial Banks'],
    'IAI': ['Investment Bankers/Brokers/Service', 'Investment Banking & Brokerage', 'Financial Exchanges & Data',
            'Financial Data & Stock Exchanges', 'Capital Markets'],
    'KIE': ['Accident &Health Insurance', 'Insurance - Diversified', 'Insurance - Life', 'Insurance - Property & Casualty',
            'Insurance - Reinsurance', 'Insurance - Specialty', 'Insurance Brokers', 'Life & Health Insurance',
            'Life Insurance', 'Multi-line Insurance', 'Property & Casualty Insurance', 'Property-Casualty Insurers',
            'Reinsurance', 'Specialty Insurers'],
    'IPAY': ['Transaction & Payment Processing Services', 'Credit Services'],
    'XBI': ['Biotechnology', 'Biotechnology: Biological Products (No Diagnostic Substances)',
            'Biotechnology: Pharmaceutical Preparations', 'Biotechnology: In Vitro & In Vivo Diagnostic Substances',
            'Biotechnology: Laboratory Analytical Instruments', 'Misc Health and Biotechnology Services'],
    'XPH': ['Drug Manufacturers - General', 'Drug Manufacturers - Specialty & Generic', 'Pharmaceuticals',
            'Medicinal Chemicals and Botanical Products'],
    'IHI': ['Medical Devices', 'Medical Instruments & Supplies', 'Medical/Dental Instruments', 'Health Care Equipment',
            'Health Care Supplies', 'Ophthalmic Goods', 'Medical Specialities',
            'Biotechnology: Electromedical & Electrotherapeutic Apparatus'],
    'IHF': ['Medical Care Facilities', 'Health Care Facilities', 'Health Care Services', 'Healthcare Plans',
            'Managed Health Care', 'Hospital/Nursing Management', 'Medical/Nursing Services', 'Health Care Distributors',
            'Medical Distribution', 'Health Information Services', 'Health Care Technology'],
    'ITA': ['Aerospace', 'Aerospace & Defense', 'Military/Government/Technical'],
    'IYT': ['Railroads', 'Rail Transportation', 'Trucking', 'Trucking Freight/Courier Services', 'Air Freight & Logistics',
            'Air Freight/Delivery Services', 'Integrated Freight & Logistics', 'Marine Shipping', 'Marine Transportation',
            'Cargo Ground Transportation', 'Passenger Ground Transportation', 'Transportation Services', 'Airlines',
            'Passenger Airlines'],
    'JETS': ['Airlines', 'Passenger Airlines'],
    'PAVE': ['Engineering & Construction', 'Construction & Engineering', 'Construction Materials',
             'Construction Machinery & Heavy Transportation Equipment', 'Construction/Ag Equipment/Trucks',
             'Water Sewer Pipeline Comm & Power Line Construction', 'Heavy Electrical Equipment',
             'Electrical Components & Equipment', 'Electrical Equipment & Parts'],
    'XME': ['Steel', 'Steel/Iron Ore', 'Aluminum', 'Copper', 'Metal Mining', 'Other Industrial Metals & Mining',
            'Other Metals and Minerals', 'Coal Mining', 'Mining & Quarrying of Nonmetallic Minerals (No Fuels)'],
    'GDX': ['Gold', 'Precious Metals'],
    'COPX': ['Copper'],
    'SLX': ['Steel', 'Steel/Iron Ore'],
    'LIT': [],
    'REZ': ['REIT - Residential', 'Multi-Family Residential REITs', 'Single-Family Residential REITs', 'Health Care REITs',
            'REIT - Healthcare Facilities', 'Self-Storage REITs'],
    'INDS': ['REIT - Industrial', 'Industrial REITs'],
    'SRVR': ['Data Center REITs', 'Telecom Tower REITs'],
    'ICLN': ['Solar', 'Utilities - Renewable'],
    'NLR': [],
    'PHO': ['Utilities - Regulated Water', 'Water Utilities', 'Water Supply'],   # not NASDAQ's 'Water Sewer Pipeline Comm &
    #        Power Line Construction': utility contractors (MasTec, Primoris, Dycom), mapped to Infrastructure
    'GRID': ['Heavy Electrical Equipment', 'Electrical Components & Equipment', 'Electrical Equipment & Parts'],
}


def members(scan: pd.DataFrame, hold: pd.DataFrame, etfs) -> set:
    """Tickers of the scan universe in any of the given industries (ETF tickers): top-10 holdings + mapped industries."""
    etfs = [str(e) for e in (etfs or [])]
    if scan is None or not len(scan) or not etfs or 'ticker' not in scan.columns:
        return set()
    uni = set(scan['ticker'].astype(str).str.strip())
    out = set()
    if hold is not None and len(hold) and {'ETF', 'ticker'} <= set(hold.columns):
        out |= set(hold.loc[hold['ETF'].astype(str).isin(etfs), 'ticker'].astype(str).str.strip()) & uni
    names = {n for e in etfs for n in STOCK_INDUSTRIES.get(e, [])}
    if names and 'industry' in scan.columns:
        ind = scan['industry'].fillna('').astype(str).str.strip()
        out |= set(scan.loc[ind.isin(names), 'ticker'].astype(str).str.strip())
    return out


def member_mask(scan: pd.DataFrame, hold: pd.DataFrame, etfs) -> pd.Series:
    """Boolean mask over `scan` rows: in any of the given industries."""
    m = members(scan, hold, etfs)
    return scan['ticker'].astype(str).str.strip().isin(m)


def via(scan_row_ticker: str, scan_industry: str, hold: pd.DataFrame, etf: str) -> str:
    """'holding' / 'industry' / 'both': why a stock is in an industry (for the hover)."""
    h = hold is not None and len(hold) and bool(((hold['ETF'].astype(str) == etf)
                                                 & (hold['ticker'].astype(str).str.strip() == scan_row_ticker)).any())
    i = str(scan_industry or '').strip() in set(STOCK_INDUSTRIES.get(etf, []))
    return 'both' if h and i else ('holding' if h else ('industry' if i else ''))
