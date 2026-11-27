
import pyodbc


# ==========================================
# SQL SERVER DATABASE CONFIGURATION
# ==========================================

SERVER = r".\SQLEXPRESS"
DATABASE = "AutoML_DB"
DRIVER = "ODBC Driver 18 for SQL Server"


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():

    connection_string = (
        f"DRIVER={{{DRIVER}}};"
        f"SERVER={SERVER};"
        f"DATABASE={DATABASE};"
        "Trusted_Connection=yes;"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
    )

    connection = pyodbc.connect(
        connection_string,
        timeout=10
    )

    return connection


# ==========================================
# TEST DATABASE CONNECTION
# ==========================================

def test_connection():

    connection = None

    try:

        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("SELECT DB_NAME()")

        database_name = cursor.fetchone()[0]

        cursor.close()

        print("Database connected successfully!")
        print("Connected Database:", database_name)

        return True

    except pyodbc.Error as error:

        print("Database connection failed!")
        print("Error:", error)

        return False

    finally:

        if connection:
            connection.close()


# ==========================================
# CREATE DATABASE TABLES
# ==========================================

def create_tables():

    connection = None

    try:

        connection = get_connection()
        cursor = connection.cursor()

        # USERS TABLE

        cursor.execute("""
            IF OBJECT_ID('Users', 'U') IS NULL
            BEGIN
                CREATE TABLE Users
                (
                    UserID INT IDENTITY(1,1) PRIMARY KEY,
                    FullName NVARCHAR(150) NOT NULL,
                    Email NVARCHAR(255) NOT NULL UNIQUE,
                    PasswordHash NVARCHAR(500) NOT NULL,
                    CreatedAt DATETIME DEFAULT GETDATE()
                )
            END
        """)

        # TRAINING HISTORY TABLE

        cursor.execute("""
            IF OBJECT_ID('TrainingHistory', 'U') IS NULL
            BEGIN
                CREATE TABLE TrainingHistory
                (
                    TrainingID INT IDENTITY(1,1) PRIMARY KEY,
                    UserID INT NOT NULL,
                    DatasetName NVARCHAR(255),
                    TargetColumn NVARCHAR(255),
                    ProblemType NVARCHAR(50),
                    Algorithm NVARCHAR(150),
                    ModelScore FLOAT,
                    CreatedAt DATETIME DEFAULT GETDATE(),

                    CONSTRAINT FK_TrainingHistory_Users
                    FOREIGN KEY (UserID)
                    REFERENCES Users(UserID)
                )
            END
        """)

        connection.commit()

        cursor.close()

        print("Database tables created successfully!")

    except pyodbc.Error as error:

        print("Table creation failed:", error)

    finally:

        if connection:
            connection.close()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    if test_connection():
        create_tables()
