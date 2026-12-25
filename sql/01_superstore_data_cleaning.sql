USE SuperstoreDB;
GO

SELECT COUNT(*) AS TotalRowsImported FROM dbo.superstore_raw;
SELECT TOP 10 * FROM dbo.superstore_raw;

---Creating table copy

USE SuperstoreDB;
GO

-- Drop staging table if re-running script
DROP TABLE IF EXISTS dbo.superstore_clean;
GO

-- Create working copy from raw table
SELECT *
INTO dbo.superstore_clean
FROM dbo.superstore_raw;
GO

-- Audit duplicate Order_ID + Product_ID combinations
WITH DuplicateCheckCTE AS (
    SELECT 
        Row_ID,
        Order_ID,
        Product_ID,
        Sales,
        Quantity,
        ROW_NUMBER() OVER (
            PARTITION BY Order_ID, Product_ID 
            ORDER BY Row_ID ASC
        ) AS RowNum
    FROM dbo.superstore_clean
)
SELECT *
FROM DuplicateCheckCTE
WHERE RowNum > 1;

WITH DuplicateDeleteCTE AS (
    SELECT 
        Row_ID,
        ROW_NUMBER() OVER (
            PARTITION BY Order_ID, Product_ID, Sales, Quantity
            ORDER BY Row_ID ASC
        ) AS RowNum
    FROM dbo.superstore_clean
)
DELETE FROM DuplicateDeleteCTE
WHERE RowNum > 1;


-- Audit NULL values across key columns
SELECT 
    SUM(CASE WHEN Order_ID IS NULL THEN 1 ELSE 0 END) AS Null_OrderID,
    SUM(CASE WHEN Order_Date IS NULL THEN 1 ELSE 0 END) AS Null_OrderDate,
    SUM(CASE WHEN Ship_Date IS NULL THEN 1 ELSE 0 END) AS Null_ShipDate,
    SUM(CASE WHEN Customer_ID IS NULL THEN 1 ELSE 0 END) AS Null_CustomerID,
    SUM(CASE WHEN City IS NULL THEN 1 ELSE 0 END) AS Null_City,
    SUM(CASE WHEN Postal_Code IS NULL THEN 1 ELSE 0 END) AS Null_PostalCode,
    SUM(CASE WHEN Sales IS NULL THEN 1 ELSE 0 END) AS Null_Sales
FROM dbo.superstore_clean;

---Inspect rows where postcode is Null
SELECT DISTINCT City, State, Postal_Code
FROM dbo.superstore_clean
WHERE Postal_Code IS NULL;


USE SuperstoreDB;
GO

-- 1. Convert Postal_Code to VARCHAR(10) so leading zeros are preserved
ALTER TABLE dbo.superstore_clean
ALTER COLUMN Postal_Code VARCHAR(10);
GO

-- 2. Impute missing Postal_Code for Burlington, Vermont (05401)
UPDATE dbo.superstore_clean
SET Postal_Code = '05401'
WHERE City = 'Burlington' 
  AND State = 'Vermont' 
  AND Postal_Code IS NULL;
GO

-- 3. Pad 4-digit East Coast ZIP codes with a leading zero (e.g., 5401 -> 05401)
UPDATE dbo.superstore_clean
SET Postal_Code = RIGHT('00000' + TRIM(Postal_Code), 5)
WHERE LEN(TRIM(Postal_Code)) = 4;
GO


-- 1. Remove leading/trailing whitespace across key categorical columns
UPDATE dbo.superstore_clean
SET 
    Order_ID      = TRIM(Order_ID),
    Ship_Mode     = TRIM(Ship_Mode),
    Customer_ID   = TRIM(Customer_ID),
    Customer_Name = TRIM(Customer_Name),
    Segment       = TRIM(Segment),
    Country       = TRIM(Country),
    City          = TRIM(City),
    State         = TRIM(State),
    Region        = TRIM(Region),
    Product_ID    = TRIM(Product_ID),
    Category      = TRIM(Category),
    Sub_Category  = TRIM(Sub_Category),
    Product_Name  = TRIM(Product_Name);
GO

-- 2. Audit for impossible dates (Ship_Date earlier than Order_Date) or negative Sales/Quantity
SELECT COUNT(*) AS InvalidDateRows
FROM dbo.superstore_clean
WHERE Ship_Date < Order_Date;

SELECT COUNT(*) AS InvalidSalesOrQtyRows
FROM dbo.superstore_clean
WHERE Sales <= 0 OR Quantity <= 0;
GO


CREATE OR ALTER VIEW dbo.vw_Superstore_Clean AS
SELECT 
    Row_ID,
    Order_ID,
    CAST(Order_Date AS DATE) AS Order_Date,
    YEAR(Order_Date) AS Order_Year,
    MONTH(Order_Date) AS Order_Month,
    CAST(Ship_Date AS DATE) AS Ship_Date,
    DATEDIFF(DAY, Order_Date, Ship_Date) AS Shipping_Days,
    Ship_Mode,
    Customer_ID,
    Customer_Name,
    Segment,
    Country,
    City,
    State,
    Postal_Code,
    Region,
    Product_ID,
    Category,
    Sub_Category,
    Product_Name,
    CAST(Sales AS DECIMAL(18, 2)) AS Sales,
    Quantity,
    CAST(Discount AS DECIMAL(18, 2)) AS Discount,
    CAST(Profit AS DECIMAL(18, 2)) AS Profit,
    CAST(CASE WHEN Sales > 0 THEN (Profit / Sales) * 100 ELSE 0 END AS DECIMAL(18, 2)) AS Profit_Margin_Pct,
    CASE 
        WHEN Profit > 0 THEN 'Profitable'
        WHEN Profit = 0 THEN 'Break-Even'
        ELSE 'Loss-Making'
    END AS Profitability_Status
FROM dbo.superstore_clean;
GO

-- Verify final cleaned row count & sample output
SELECT COUNT(*) AS FinalCleanRows FROM dbo.vw_Superstore_Clean;
SELECT TOP 10 * FROM dbo.vw_Superstore_Clean;