"""
Demo PySpark - Phân tích dữ liệu tin tức tài chính với Spark.
"""
import json

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, length, split, size, avg, count, desc
    from pyspark.ml.feature import Tokenizer, CountVectorizer, StringIndexer
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
except ImportError:
    print("PySpark chua cai. Chay: pip install pyspark")
    exit()


def main():
    spark = SparkSession.builder \
        .appName("FinancialNewsAnalysis") \
        .master("local[*]") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    print("Spark session created")

    with open("data/raw_news.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    df = spark.createDataFrame(data)
    print(f"\nTong so bai: {df.count()}")
    df.printSchema()

    print("\n--- Phan bo nhan ---")
    df.groupBy("label").count().orderBy(desc("count")).show()

    print("--- Phan bo theo nguon ---")
    df.groupBy("source").count().orderBy(desc("count")).show()

    print("--- Nguon x nhan ---")
    df.groupBy("source", "label").count().orderBy("source", desc("count")).show()

    df = df.withColumn("text", col("title"))
    df = df.withColumn("text_length", length(col("text")))
    df = df.withColumn("word_count", size(split(col("text"), " ")))

    print("--- Thong ke do dai ---")
    df.select(
        avg("text_length").alias("avg_length"),
        avg("word_count").alias("avg_words")
    ).show()

    print("\n--- Spark ML Pipeline ---")
    indexer = StringIndexer(inputCol="label", outputCol="label_index")
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    cv = CountVectorizer(inputCol="words", outputCol="features", vocabSize=3000)
    lr = LogisticRegression(featuresCol="features", labelCol="label_index", maxIter=100)
    pipeline = Pipeline(stages=[indexer, tokenizer, cv, lr])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"Train: {train_df.count()} | Test: {test_df.count()}")

    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label_index", predictionCol="prediction", metricName="accuracy"
    )
    accuracy = evaluator.evaluate(predictions)
    print(f"Spark ML Accuracy: {accuracy:.4f}")

    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label_index", predictionCol="prediction", metricName="f1"
    )
    f1 = f1_eval.evaluate(predictions)
    print(f"Spark ML F1-Score: {f1:.4f}")

    print("\n--- Sample Predictions ---")
    predictions.select("text", "label", "prediction").show(5, truncate=50)

    spark.stop()
    print("\nDone!")


if __name__ == "__main__":
    main()