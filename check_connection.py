
import pyodbc

from database import get_connection


try:

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("SELECT @@SERVERNAME, DB_NAME()")

    result = cursor.fetchone()

    print("--------------------------------")
    print("SQL SERVER CONNECTION SUCCESSFUL")
    print("--------------------------------")

    print("Server:", result[0])
    print("Database:", result[1])

    cursor.close()
    connection.close()

except Exception as error:

    print("--------------------------------")
    print("DATABASE CONNECTION FAILED")
    print("--------------------------------")

    print(error)
