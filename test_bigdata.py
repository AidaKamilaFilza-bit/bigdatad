
# Question 5(a) - PySpark + Streamlit K-Means Clustering System
# Dataset: hack_data.csv
# -------------------------------------------------
# Spark Windows hostname fix
# MUST be before importing PySpark
# -------------------------------------------------

import os

os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

os.environ["PYSPARK_SUBMIT_ARGS"] = (
    "--conf spark.driver.host=127.0.0.1 "
    "--conf spark.driver.bindAddress=127.0.0.1 "
    "--conf spark.local.hostname=localhost "
    "--conf spark.ui.enabled=false "
    "pyspark-shell"
)

import io
import tempfile
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator


# Optional Windows setting
os.environ["HADOOP_HOME"] = "C:/tmp/hadoop"

# -------------------------------------------------
# Streamlit Page Setting
# -------------------------------------------------
st.set_page_config(page_title="TechnologyKu Hacker Clustering System", layout="wide")

st.title("TechnologyKu Hacker Clustering System using PySpark K-Means")
st.write(
    "This web-based system uses PySpark to analyse the hack_data.csv dataset "
    "and group attack sessions using K-Means clustering."
)

# -------------------------------------------------
# Start Spark Session
# -------------------------------------------------
@st.cache_resource
def get_spark():
    spark = (
        SparkSession.builder
        .appName("HackerAttackClustering")
        .master("local[*]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.local.hostname", "localhost")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    return spark

# -------------------------------------------------
# Helper Functions
# -------------------------------------------------
def safe_preview(df, n=20):
    return df.limit(n).toPandas()

def schema_to_pandas(df):
    rows = []
    for field in df.schema.fields:
        rows.append({
            "Column": field.name,
            "Data Type": str(field.dataType),
            "Nullable": field.nullable
        })
    return pd.DataFrame(rows)

def get_missing_values(df):
    missing_exprs = [
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in df.columns
    ]
    missing_df = df.select(missing_exprs).toPandas().T.reset_index()
    missing_df.columns = ["Column", "Missing Count"]
    return missing_df

# -------------------------------------------------
# Sidebar Settings
# -------------------------------------------------
st.sidebar.header("Clustering Settings")
k_value = st.sidebar.selectbox(
    "Select number of clusters (k)",
    options=[2, 3],
    index=1,
    help="The company suspects either 2 or 3 hackers."
)
seed_value = st.sidebar.number_input("Random Seed", min_value=1, value=42, step=1)
show_sample_rows = st.sidebar.slider("Preview Rows", 5, 50, 10, 5)

uploaded_file = st.file_uploader("Upload hack_data.csv", type=["csv"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(uploaded_file.getvalue())
        temp_path = tmp.name

    try:
        # -------------------------------------------------
        # Step 2: Upload and Load Data
        # -------------------------------------------------
        df = spark.read.csv(temp_path, header=True, inferSchema=True)

        # -------------------------------------------------
        # Step 3: Preview Dataset and Basic Information
        # -------------------------------------------------
        st.subheader("Step 1: Dataset Preview")
        st.dataframe(safe_preview(df, show_sample_rows), use_container_width=True)

        row_count = df.count()
        col_count = len(df.columns)

        c1, c2 = st.columns(2)
        c1.metric("Number of Rows", row_count)
        c2.metric("Number of Columns", col_count)

        st.subheader("Step 2: Schema Analysis")
        st.dataframe(schema_to_pandas(df), use_container_width=True)

        st.subheader("Step 3: Missing Value Analysis")
        st.dataframe(get_missing_values(df), use_container_width=True)

        # -------------------------------------------------
        # Step 4: Prepare Data
        # Location is removed because it is categorical and may be unreliable due to VPN usage.
        # -------------------------------------------------
        selected_numeric_cols = [
            "Session_Connection_Time",
            "Bytes Transferred",
            "Kali_Trace_Used",
            "Servers_Corrupted",
            "Pages_Corrupted",
            "WPM_Typing_Speed"
        ]

        st.subheader("Step 4: Selected Numeric Columns for Clustering")
        st.write(selected_numeric_cols)
        st.info("The Location column is excluded because it is categorical and attackers may use VPNs.")

        working_df = df
        for col_name in selected_numeric_cols:
            working_df = working_df.withColumn(col_name, F.col(col_name).cast("double"))

        df_clean = working_df.dropna(subset=selected_numeric_cols)

        st.write(f"Rows before cleaning: {row_count}")
        st.write(f"Rows after removing missing values: {df_clean.count()}")

        # -------------------------------------------------
        # Step 5: Create Feature Vector
        # -------------------------------------------------
        assembler = VectorAssembler(
            inputCols=selected_numeric_cols,
            outputCol="features_raw",
            handleInvalid="skip"
        )

        assembled_df = assembler.transform(df_clean)

        # -------------------------------------------------
        # Step 6: Scale Features
        # -------------------------------------------------
        scaler = StandardScaler(
            inputCol="features_raw",
            outputCol="features",
            withStd=True,
            withMean=True
        )

        scaler_model = scaler.fit(assembled_df)
        scaled_df = scaler_model.transform(assembled_df)

        st.subheader("Step 5 & 6: Feature Vector and Scaled Features")
        feature_sample = scaled_df.select(
            F.col("features_raw").cast("string").alias("Raw Features"),
            F.col("features").cast("string").alias("Scaled Features")
        ).limit(10).toPandas()
        st.dataframe(feature_sample, use_container_width=True)

        # -------------------------------------------------
        # Step 7: Run K-Means Clustering
        # -------------------------------------------------
        kmeans = KMeans(
            featuresCol="features",
            predictionCol="cluster",
            k=int(k_value),
            seed=int(seed_value)
        )

        model = kmeans.fit(scaled_df)
        clustered_df = model.transform(scaled_df)

        # -------------------------------------------------
        # Evaluation
        # -------------------------------------------------
        evaluator = ClusteringEvaluator(
            featuresCol="features",
            predictionCol="cluster",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean"
        )

        silhouette = evaluator.evaluate(clustered_df)

        st.subheader("Step 7: K-Means Clustering Result")
        st.metric("Silhouette Score", f"{silhouette:.4f}")

        # Cluster Distribution
        st.subheader("Cluster Distribution")
        cluster_counts = (
            clustered_df.groupBy("cluster")
            .count()
            .orderBy("cluster")
            .toPandas()
        )
        st.dataframe(cluster_counts, use_container_width=True)
        st.bar_chart(cluster_counts.set_index("cluster"))

        # Cluster Centers
        st.subheader("Cluster Centers")
        centers = model.clusterCenters()
        centers_df = pd.DataFrame(centers, columns=selected_numeric_cols)
        centers_df.index = [f"Cluster {i}" for i in range(len(centers_df))]
        st.dataframe(centers_df, use_container_width=True)

        # Cluster-wise Summary
        st.subheader("Cluster-wise Numeric Summary")
        agg_exprs = []
        for c in selected_numeric_cols:
            agg_exprs.append(F.avg(c).alias(f"{c}_mean"))
            agg_exprs.append(F.stddev(c).alias(f"{c}_std"))

        cluster_summary = (
            clustered_df.groupBy("cluster")
            .agg(*agg_exprs)
            .orderBy("cluster")
            .toPandas()
        )
        st.dataframe(cluster_summary, use_container_width=True)

        # Sample Clustered Data
        st.subheader("Sample Clustered Data")
        sample_clustered = clustered_df.select(
            "Session_Connection_Time",
            "Bytes Transferred",
            "Kali_Trace_Used",
            "Servers_Corrupted",
            "Pages_Corrupted",
            "WPM_Typing_Speed",
            "cluster"
        ).limit(100).toPandas()
        st.dataframe(sample_clustered, use_container_width=True)

        # Short Interpretation
        st.subheader("Interpretation")
        if int(k_value) == 3:
            st.write(
                "Using k = 3, the attack sessions are grouped into three possible hacker behaviour patterns. "
                "Each cluster may represent one hacker profile based on session duration, data transferred, "
                "typing speed, and number of corrupted servers/pages."
            )
        else:
            st.write(
                "Using k = 2, the attack sessions are grouped into two main behaviour patterns. "
                "This can be compared with k = 3 to evaluate whether the third hacker may have been involved."
            )

        # Download Output
        st.subheader("Download Clustered Output")
        output_pdf = clustered_df.select(*df.columns, "cluster").toPandas()

        csv_buffer = io.StringIO()
        output_pdf.to_csv(csv_buffer, index=False)

        st.download_button(
            label="Download Clustered CSV",
            data=csv_buffer.getvalue(),
            file_name="technologyku_clustered_output.csv",
            mime="text/csv"
        )

    finally:
        try:
            os.unlink(temp_path)
        except Exception:
            pass

else:
    st.info("Please upload hack_data.csv to begin clustering analysis.")
