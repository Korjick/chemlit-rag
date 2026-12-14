import os

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://chemlit:chemlit@localhost:5434/chemlit")


def connect(autocommit: bool = False) -> psycopg.Connection:
    connection = psycopg.connect(DATABASE_URL, autocommit=autocommit)
    register_vector(connection)
    return connection
