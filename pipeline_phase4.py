import argparse
import json
import psycopg2 # requires psycopg2-binary
from datetime import datetime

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


def insert_flags(cursor, survey_epoch, flags_data):
    """
    Inserts a list of flag JSON objects into the database.
    """
    insert_query = """
    INSERT INTO dgms_compliance_flags 
    (survey_epoch, measurement_type, measured_value, threshold, dgms_clause, status, geom, timestamp)
    VALUES (%s, %s, %s, %s, %s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s)
    """
    
    count = 0
    for flag in flags_data:
        lon = flag['location']['lon']
        lat = flag['location']['lat']
        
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
    parser = argparse.ArgumentParser(description="Phase 4: Storage and Audit Layer")
    parser.add_argument("--flags_file", required=True, help="Path to the Phase 2 JSON flags report")
    parser.add_argument("--survey_epoch", required=True, help="Survey date epoch (e.g. 2019-01-01)")
    parser.add_argument("--db_url", required=True, help="PostgreSQL connection string (e.g., postgresql://user:pass@localhost:5432/dgms)")
    args = parser.parse_args()

    print(f"Connecting to database at {args.db_url}...")
    try:
        conn = psycopg2.connect(args.db_url)
        cursor = conn.cursor()
        
        setup_database(cursor)
        
        # Load flags
        with open(args.flags_file, 'r') as f:
            report_data = json.load(f)
            flags_data = report_data.get('violations', [])
            
        print(f"Inserting {len(flags_data)} flags from {args.flags_file}...")
        inserted_count = insert_flags(cursor, args.survey_epoch, flags_data)
        
        conn.commit()
        print(f"Successfully committed {inserted_count} records to the audit database.")
        
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Database operation failed: {e}")

if __name__ == "__main__":
    main()
