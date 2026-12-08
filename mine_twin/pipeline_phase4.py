import argparse
import json
import math

from rasterio.crs import CRS
from rasterio.warp import transform

def setup_database(cursor):
    """
    Creates the required schema for the audit layer if it doesn't exist.
    """
    print("Setting up PostGIS database schema...")
    
    # Create extension if not exists
    cursor.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
    
    # Create the flags table
    create_table_query = """
    CREATE TABLE IF NOT EXISTS dgms_compliance_flags (
        id SERIAL PRIMARY KEY,
        survey_epoch DATE NOT NULL,
        feature_id VARCHAR(100),
        measurement_type VARCHAR(50) NOT NULL,
        measured_value FLOAT NOT NULL,
        threshold FLOAT NOT NULL,
        dgms_clause TEXT NOT NULL,
        status VARCHAR(50) NOT NULL,
        geom geometry(Point, 4326),
        timestamp TIMESTAMP NOT NULL
    );
    """
    cursor.execute(create_table_query)


def flag_coordinates(flags_data, source_crs=None):
    """Convert report locations to WGS84 before inserting any rows."""
    crs = None
    for flag in flags_data:
        location = flag.get("location") or {}
        if "lon" in location and "lat" in location:
            lon, lat = float(location["lon"]), float(location["lat"])
        elif "x" in location and "y" in location:
            if crs is None:
                if not source_crs or source_crs == "unknown":
                    raise ValueError("Report x/y locations require an explicit coordinate reference.")
                crs = CRS.from_user_input(source_crs)
            x, y = float(location["x"]), float(location["y"])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Report location must contain finite coordinates.")
            longitudes, latitudes = transform(crs, CRS.from_epsg(4326), [x], [y])
            lon, lat = longitudes[0], latitudes[0]
        else:
            raise ValueError("Report flag is missing a usable location.")
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Report location falls outside valid longitude/latitude bounds.")
        yield flag, lon, lat


def insert_flags(cursor, survey_epoch, flags_data, source_crs=None):
    """
    Inserts a list of flag JSON objects into the database.
    """
    insert_query = """
    INSERT INTO dgms_compliance_flags 
    (survey_epoch, measurement_type, measured_value, threshold, dgms_clause, status, geom, timestamp)
    VALUES (%s, %s, %s, %s, %s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s)
    """
    
    count = 0
    for flag, lon, lat in list(flag_coordinates(flags_data, source_crs)):
        cursor.execute(insert_query, (
            survey_epoch,
            flag['violation_type'],
            flag['measured_value'],
            flag['threshold'],
            flag['dgms_clause'],
            flag['status'],
            lon,
            lat,
            flag['timestamp']
        ))
        count += 1
    
    return count

def main():
    import psycopg2

    parser = argparse.ArgumentParser(description="Phase 4: Storage and Audit Layer")
    parser.add_argument("--flags_file", required=True, help="Path to the Phase 2 JSON flags report")
    parser.add_argument("--survey_epoch", required=True, help="Survey date epoch (e.g. 2019-01-01)")
    parser.add_argument("--db_url", required=True, help="PostgreSQL connection string (e.g., postgresql://user:pass@localhost:5432/dgms)")
    args = parser.parse_args()

    print("Connecting to the audit database...")
    try:
        conn = psycopg2.connect(args.db_url)
        cursor = conn.cursor()
        
        setup_database(cursor)
        
        # Load flags. Phase 2 reports now use "results", because they carry
        # INDETERMINATE entries alongside breaches rather than violations
        # alone; "violations" is still read so older reports keep ingesting.
        with open(args.flags_file, 'r') as f:
            report_data = json.load(f)
            flags_data = report_data.get('results')
            if flags_data is None:
                flags_data = report_data.get('violations', [])

        by_status = {}
        for flag in flags_data:
            status = flag.get('status', 'UNKNOWN')
            by_status[status] = by_status.get(status, 0) + 1

        print(f"Inserting {len(flags_data)} records from {args.flags_file}...")
        if by_status:
            print("  " + ", ".join(f"{s}: {n}" for s, n in sorted(by_status.items())))
        if by_status.get('INDETERMINATE'):
            print("  NOTE: INDETERMINATE records are stored as evidence of what was")
            print("  measured; they are NOT breaches. Filter on status when auditing.")
        inserted_count = insert_flags(cursor, args.survey_epoch, flags_data,
                                      report_data.get("crs"))
        
        conn.commit()
        print(f"Successfully committed {inserted_count} records to the audit database.")
        
        cursor.close()
        conn.close()
    except Exception as e:
        parser.exit(1, f"Database operation failed: {e}\n")

if __name__ == "__main__":
    main()
