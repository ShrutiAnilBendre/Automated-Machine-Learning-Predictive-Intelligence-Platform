
-- =========================================
-- AUTOML DATABASE
-- =========================================

IF DB_ID('AutoML_DB') IS NULL
BEGIN
    CREATE DATABASE AutoML_DB;
END;
GO

USE AutoML_DB;
GO


-- =========================================
-- USERS TABLE
-- =========================================

IF OBJECT_ID('Users', 'U') IS NULL
BEGIN

    CREATE TABLE Users
    (
        UserID INT IDENTITY(1,1) PRIMARY KEY,

        FullName NVARCHAR(150) NOT NULL,

        Email NVARCHAR(255) NOT NULL UNIQUE,

        PasswordHash NVARCHAR(500) NOT NULL,

        CreatedAt DATETIME DEFAULT GETDATE()
    );

END;
GO


-- =========================================
-- TRAINING HISTORY TABLE
-- =========================================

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

    );

END;
GO


-- =========================================
-- CHECK DATABASE TABLES
-- =========================================

SELECT * FROM Users;

SELECT * FROM TrainingHistory;
GO
