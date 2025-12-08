from pyspark.sql import SparkSession
import threading

class SparkMonitor:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SparkMonitor, cls).__new__(cls)
                cls._instance._initialize_spark()
        return cls._instance
    
    def _initialize_spark(self):
        self.spark = SparkSession.builder \
            .appName("CrimeAnalysisApp") \
            .config("spark.eventLog.enabled", "true") \
            .config("spark.eventLog.dir", "file:///tmp/spark-events") \
            .config("spark.ui.port", "4040") \
            .getOrCreate()
        
        print("Spark UI available at: http://localhost:4040")
    
    def get_spark(self):
        return self.spark

# Initialize the Spark session when this module is imported
spark_monitor = SparkMonitor()
