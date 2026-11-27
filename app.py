
import os
import uuid
import joblib
import pyodbc
import numpy as np
import pandas as pd

from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# CLASSIFICATION ALGORITHMS
# ==================================================

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    BayesianRidge,
    SGDClassifier,
    SGDRegressor,
    PassiveAggressiveClassifier,
    PassiveAggressiveRegressor,
    Perceptron,
    HuberRegressor
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)

from sklearn.svm import (
    SVC,
    SVR
)

from sklearn.naive_bayes import GaussianNB

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    HistGradientBoostingRegressor,
    IsolationForest
)

# ==================================================
# OPTIONAL XGBOOST SUPPORT
# ==================================================

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True

except ImportError:
    XGBOOST_AVAILABLE = False


# ==================================================
# FLASK CONFIGURATION
# ==================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "automl-pro-development-secret-change-this"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_FOLDER = os.path.join(BASE_DIR, "saved_models")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MODEL_FOLDER"] = MODEL_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


# ==================================================
# DATABASE CONNECTION
# ==================================================

CONNECTION_STRING = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=LAPTOP-PK4PU6NN\\SQLEXPRESS;"
    "DATABASE=AutoML_DB;"
    "Trusted_Connection=yes;"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;"
)


def get_db_connection():
    return pyodbc.connect(CONNECTION_STRING)


# ==================================================
# LOGIN DECORATOR
# ==================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ==================================================
# DATABASE PROJECT SAVING
# ==================================================

def save_project_to_database(
    project_name,
    dataset_name,
    file_path,
    total_rows,
    total_columns,
    problem_type,
    selected_model,
    model_path,
    score,
    status,
    processed_path=None
):

    connection = get_db_connection()
    cursor = connection.cursor()

    try:

        user_id = session.get("user_id")

        if not user_id:
            raise ValueError("User session not found.")

        cursor.execute(
            """
            SELECT user_id
            FROM dbo.users
            WHERE user_id = ?
            """,
            (user_id,)
        )

        if cursor.fetchone() is None:
            raise ValueError("User does not exist in dbo.users.")

        cursor.execute("""
            SELECT COLUMNPROPERTY(
                OBJECT_ID('dbo.automl_projects'),
                'project_id',
                'IsIdentity'
            )
        """)

        identity_result = cursor.fetchone()
        is_identity = identity_result and identity_result[0] == 1

        columns = [
            "user_id",
            "project_name",
            "dataset_name",
            "file_path",
            "total_rows",
            "total_columns",
            "target_column",
            "problem_type",
            "selected_model",
            "model_path",
            "score",
            "status",
            "created_at",
            "processed_path",
            "preprocessing_done"
        ]

        values = [
            user_id,
            project_name,
            dataset_name,
            file_path,
            int(total_rows),
            int(total_columns),
            None,
            problem_type,
            selected_model,
            model_path,
            float(score) if score is not None else None,
            status,
            datetime.now(),
            processed_path,
            1 if processed_path else 0
        ]

        if not is_identity:

            cursor.execute("""
                SELECT ISNULL(MAX(project_id), 0) + 1
                FROM dbo.automl_projects
            """)

            new_id = cursor.fetchone()[0]

            columns.insert(0, "project_id")
            values.insert(0, new_id)

        placeholders = ", ".join(["?"] * len(values))

        sql = f"""
            INSERT INTO dbo.automl_projects
            ({", ".join(columns)})
            VALUES ({placeholders})
        """

        cursor.execute(sql, values)
        connection.commit()

        return True

    except Exception as error:

        connection.rollback()
        print("PROJECT SAVE ERROR:", repr(error))
        raise

    finally:

        cursor.close()
        connection.close()


# ==================================================
# DATASET HELPERS
# ==================================================

def read_dataset(file_path):

    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError("Dataset file not found.")

    return pd.read_csv(file_path)


def get_dataset_from_session():

    file_path = session.get("dataset_path")

    if not file_path:
        raise ValueError("Please upload a dataset first.")

    return read_dataset(file_path)


def get_training_dataset_from_session():

    file_path = (
        session.get("processed_path")
        or session.get("dataset_path")
    )

    if not file_path:
        raise ValueError("Please upload a dataset first.")

    return read_dataset(file_path)


def clean_dataset(df):

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")

    df = df.drop_duplicates()

    if df.empty:
        raise ValueError("Dataset is empty after cleaning.")

    return df


# ==================================================
# PREPROCESSING
# ==================================================

def create_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            )

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder)
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No usable input columns found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def save_processed_dataset(df):

    filename = (
        "processed_"
        + uuid.uuid4().hex[:10]
        + ".csv"
    )

    path = os.path.join(UPLOAD_FOLDER, filename)

    df.to_csv(path, index=False)

    session["processed_path"] = path

    return path


# ==================================================
# HOME
# ==================================================

@app.route("/")
def index():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return render_template("index.html")


# ==================================================
# REGISTER
# ==================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form.get(
            "full_name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        if not full_name or not email or not password:
            flash("Please fill all fields.", "danger")
            return redirect(url_for("register"))

        if len(password) < 6:
            flash(
                "Password must contain at least 6 characters.",
                "danger"
            )
            return redirect(url_for("register"))

        connection = get_db_connection()
        cursor = connection.cursor()

        try:

            cursor.execute(
                """
                SELECT user_id
                FROM dbo.users
                WHERE email = ?
                """,
                (email,)
            )

            if cursor.fetchone():
                flash("Email already registered.", "warning")
                return redirect(url_for("register"))

            hashed_password = generate_password_hash(password)

            cursor.execute(
                """
                INSERT INTO dbo.users
                    (full_name, email, password, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    full_name,
                    email,
                    hashed_password,
                    datetime.now()
                )
            )

            connection.commit()

            flash("Registration successful. Please login.", "success")
            return redirect(url_for("login"))

        except Exception as error:

            connection.rollback()
            print("REGISTER ERROR:", repr(error))

            flash(
                "Registration failed. Check database settings.",
                "danger"
            )

        finally:

            cursor.close()
            connection.close()

    return render_template("register.html")


# ==================================================
# LOGIN
# ==================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        connection = get_db_connection()
        cursor = connection.cursor()

        try:

            cursor.execute(
                """
                SELECT user_id, full_name, email, password
                FROM dbo.users
                WHERE email = ?
                """,
                (email,)
            )

            user = cursor.fetchone()

            if user and check_password_hash(user[3], password):

                session.clear()

                session["user_id"] = user[0]
                session["full_name"] = user[1]
                session["email"] = user[2]

                flash("Login successful.", "success")

                return redirect(url_for("dashboard"))

            flash("Invalid email or password.", "danger")

        except Exception as error:

            print("LOGIN ERROR:", repr(error))
            flash("Login failed. Check database connection.", "danger")

        finally:

            cursor.close()
            connection.close()

    return render_template("login.html")


# ==================================================
# LOGOUT
# ==================================================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "info")

    return redirect(url_for("login"))


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/dashboard")
@login_required
def dashboard():

    connection = get_db_connection()
    cursor = connection.cursor()

    projects = []

    total_datasets = 0
    total_models = 0
    total_trainings = 0
    best_score = 0

    try:

        user_id = session["user_id"]

        # ==========================================
        # FETCH TRAINING HISTORY
        # ==========================================

        cursor.execute(
            """
            SELECT
                project_id,
                project_name,
                dataset_name,
                problem_type,
                selected_model,
                score,
                status,
                created_at
            FROM dbo.automl_projects
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,)
        )

        projects = cursor.fetchall()

        # ==========================================
        # FETCH PLATFORM STATISTICS
        # ==========================================

        cursor.execute(
            """
            SELECT
                COUNT(DISTINCT dataset_name) AS total_datasets,
                COUNT(DISTINCT selected_model) AS total_models,
                COUNT(*) AS total_trainings,
                ISNULL(MAX(score), 0) AS best_score
            FROM dbo.automl_projects
            WHERE user_id = ?
            """,
            (user_id,)
        )

        statistics = cursor.fetchone()

        if statistics:

            total_datasets = statistics[0] or 0
            total_models = statistics[1] or 0
            total_trainings = statistics[2] or 0
            best_score = statistics[3] or 0

        best_score = round(float(best_score), 2)

    except Exception as error:

        print("DASHBOARD ERROR:", repr(error))

        flash(
            "Could not load dashboard statistics.",
            "warning"
        )

    finally:

        cursor.close()
        connection.close()

    return render_template(
        "dashboard.html",
        user_name=session.get("full_name", "User"),
        projects=projects,
        total_datasets=total_datasets,
        total_models=total_models,
        total_trainings=total_trainings,
        best_score=best_score
    )


# ==================================================
# WORKSPACE
# ==================================================

@app.route("/workspace")
@login_required
def workspace():

    return render_template("workspace.html")


# ==================================================
# UPLOAD DATASET
# ==================================================

@app.route("/upload", methods=["POST"])
@login_required
def upload():

    uploaded_file = request.files.get("dataset")

    if not uploaded_file or not uploaded_file.filename:
        flash("Please select a CSV file.", "danger")
        return redirect(url_for("workspace"))

    if not uploaded_file.filename.lower().endswith(".csv"):
        flash("Only CSV files are supported.", "danger")
        return redirect(url_for("workspace"))

    filename = (
        uuid.uuid4().hex[:10]
        + "_"
        + os.path.basename(uploaded_file.filename)
    )

    file_path = os.path.join(UPLOAD_FOLDER, filename)

    try:

        uploaded_file.save(file_path)

        df = read_dataset(file_path)
        df = clean_dataset(df)

        session["dataset_path"] = file_path
        session["dataset_name"] = uploaded_file.filename
        session["processed_path"] = None

        # Clear old model when a new dataset is uploaded
        session.pop("model_path", None)
        session.pop("best_model", None)
        session.pop("problem_type", None)
        session.pop("model_metrics", None)
        session.pop("model_score", None)
        session.pop("metric_name", None)
        session.pop("feature_columns", None)

        flash(
            f"Dataset uploaded successfully: {len(df)} rows and {len(df.columns)} columns.",
            "success"
        )

    except Exception as error:

        print("UPLOAD ERROR:", repr(error))

        if os.path.exists(file_path):
            os.remove(file_path)

        flash("Could not read the CSV dataset.", "danger")

    return redirect(url_for("workspace"))


# ==================================================
# PREPROCESSING PAGE
# ==================================================

@app.route("/preprocessing", methods=["GET", "POST"])
@login_required
def preprocessing():

    try:

        df = get_dataset_from_session()

        if request.method == "POST":

            df = clean_dataset(df)

            numeric_columns = df.select_dtypes(
                include=["number"]
            ).columns

            for column in numeric_columns:

                if df[column].isna().any():
                    df[column] = df[column].fillna(
                        df[column].median()
                    )

            categorical_columns = df.select_dtypes(
                exclude=["number"]
            ).columns

            for column in categorical_columns:

                if df[column].isna().any():

                    mode = df[column].mode()

                    if not mode.empty:
                        df[column] = df[column].fillna(mode.iloc[0])

            processed_path = save_processed_dataset(df)

            # Clear old trained model after preprocessing changes
            session.pop("model_path", None)
            session.pop("best_model", None)
            session.pop("problem_type", None)
            session.pop("model_metrics", None)
            session.pop("model_score", None)
            session.pop("metric_name", None)
            session.pop("feature_columns", None)

            flash("Preprocessing completed successfully.", "success")

            return redirect(url_for("preprocessing"))

        return render_template(
            "preprocessing.html",
            columns=df.columns.tolist(),
            rows=len(df),
            total_columns=len(df.columns),
            preview=df.head(10).to_html(
                classes="table table-striped table-bordered",
                index=False,
                border=0
            ),
            processed=bool(session.get("processed_path"))
        )

    except Exception as error:

        print("PREPROCESSING ERROR:", repr(error))
        flash(str(error), "danger")

        return redirect(url_for("workspace"))


# ==================================================
# DOWNLOAD PROCESSED DATASET
# ==================================================

@app.route("/download_processed")
@login_required
def download_processed():

    path = session.get("processed_path")

    if not path or not os.path.exists(path):
        flash("No processed dataset available.", "warning")
        return redirect(url_for("preprocessing"))

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_dataset.csv"
    )


# ==================================================
# MODEL TRAINING AND EVALUATION
# ==================================================

@app.route("/train", methods=["POST"])
@login_required
def train():

    try:

        problem_type = request.form.get(
            "problem_type", ""
        ).strip().lower()

        allowed_types = [
            "classification",
            "regression",
            "anomaly detection"
        ]

        if problem_type not in allowed_types:
            raise ValueError("Please select a valid problem type.")

        dataset_path = (
            session.get("processed_path")
            or session.get("dataset_path")
        )

        if not dataset_path or not os.path.exists(dataset_path):
            raise ValueError("Please upload a dataset first.")

        df = clean_dataset(read_dataset(dataset_path))

        if len(df.columns) < 2:
            raise ValueError(
                "Dataset must contain at least two columns."
            )

        model_results = []

        if problem_type in ["classification", "regression"]:

            X = df.iloc[:, :-1].copy()
            y = df.iloc[:, -1].copy()

            valid_rows = y.notna()

            X = X.loc[valid_rows]
            y = y.loc[valid_rows]

            if len(X) < 5:
                raise ValueError(
                    "Not enough valid rows to train a model."
                )

            if y.nunique() < 2:
                raise ValueError(
                    "Target column must contain at least two different values."
                )

            # ==========================================
            # CLASSIFICATION
            # ==========================================

            if problem_type == "classification":

                if y.nunique() > 50:
                    raise ValueError(
                        "Classification target has too many unique values. "
                        "Please check your dataset."
                    )

                class_counts = y.value_counts()

                if class_counts.min() < 2:
                    raise ValueError(
                        "Every class needs at least two records "
                        "for a stratified train/test split."
                    )

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y
                )

                # ======================================
                # CLASSIFICATION ALGORITHM LIST
                # ======================================

                models = {

                    "Logistic Regression": LogisticRegression(
                        max_iter=2000
                    ),

                    "Decision Tree Classifier": DecisionTreeClassifier(
                        random_state=42
                    ),

                    "Random Forest Classifier": RandomForestClassifier(
                        n_estimators=150,
                        random_state=42
                    ),

                    "Extra Trees Classifier": ExtraTreesClassifier(
                        n_estimators=150,
                        random_state=42
                    ),

                    "Gradient Boosting Classifier": GradientBoostingClassifier(
                        random_state=42
                    ),

                    "AdaBoost Classifier": AdaBoostClassifier(
                        random_state=42
                    ),

                    "K-Nearest Neighbors": KNeighborsClassifier(
                        n_neighbors=5
                    ),

                    "Support Vector Machine": SVC(
                        probability=True,
                        random_state=42
                    ),

                    "Gaussian Naive Bayes": GaussianNB(),

                    "Linear Discriminant Analysis": LinearDiscriminantAnalysis(),

                    "Quadratic Discriminant Analysis": QuadraticDiscriminantAnalysis(),

                    "Perceptron": Perceptron(
                        max_iter=2000,
                        random_state=42
                    ),

                    "SGD Classifier": SGDClassifier(
                        max_iter=2000,
                        random_state=42
                    ),

                    "Passive Aggressive Classifier": PassiveAggressiveClassifier(
                        max_iter=2000,
                        random_state=42
                    )
                }

                # XGBoost classification requires encoded integer classes.
                if XGBOOST_AVAILABLE:

                    try:

                        target_values = sorted(
                            pd.Series(y).unique().tolist()
                        )

                        if (
                            all(
                                isinstance(value, (int, np.integer))
                                for value in target_values
                            )
                            and target_values == list(range(len(target_values)))
                        ):

                            models["XGBoost Classifier"] = XGBClassifier(
                                n_estimators=100,
                                max_depth=5,
                                learning_rate=0.1,
                                random_state=42,
                                eval_metric="mlogloss"
                            )

                    except Exception as xgb_error:

                        print(
                            "XGBOOST CLASSIFICATION SETUP ERROR:",
                            repr(xgb_error)
                        )

                best_score = -1
                best_model = None
                best_name = None
                best_metrics = {}

                # ======================================
                # TRAIN AND EVALUATE ALL CLASSIFIERS
                # ======================================

                for name, algorithm in models.items():

                    try:

                        pipeline = Pipeline([
                            ("preprocessor", create_preprocessor(X_train)),
                            ("model", algorithm)
                        ])

                        pipeline.fit(X_train, y_train)

                        train_predictions = pipeline.predict(X_train)
                        test_predictions = pipeline.predict(X_test)

                        train_accuracy = accuracy_score(
                            y_train,
                            train_predictions
                        )

                        test_accuracy = accuracy_score(
                            y_test,
                            test_predictions
                        )

                        precision = precision_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                        recall = recall_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                        f1 = f1_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                        model_results.append({
                            "model": name,

                            "train_accuracy": round(
                                train_accuracy * 100, 2
                            ),

                            "test_accuracy": round(
                                test_accuracy * 100, 2
                            ),

                            "precision": round(
                                precision * 100, 2
                            ),

                            "recall": round(
                                recall * 100, 2
                            ),

                            "f1_score": round(
                                f1 * 100, 2
                            )
                        })

                        if test_accuracy > best_score:

                            best_score = test_accuracy
                            best_model = pipeline
                            best_name = name

                            best_metrics = {
                                "accuracy": round(
                                    test_accuracy * 100, 2
                                ),

                                "train_accuracy": round(
                                    train_accuracy * 100, 2
                                ),

                                "precision": round(
                                    precision * 100, 2
                                ),

                                "recall": round(
                                    recall * 100, 2
                                ),

                                "f1_score": round(
                                    f1 * 100, 2
                                )
                            }

                    except Exception as model_error:

                        print(
                            "CLASSIFICATION MODEL ERROR:",
                            name,
                            repr(model_error)
                        )

                if best_model is None:
                    raise ValueError(
                        "All classification models failed."
                    )

                score = best_score
                metric_name = "Accuracy"

            # ==========================================
            # REGRESSION
            # ==========================================

            else:

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42
                )

                # ======================================
                # REGRESSION ALGORITHM LIST
                # ======================================

                models = {

                    "Linear Regression": LinearRegression(),

                    "Ridge Regression": Ridge(),

                    "Lasso Regression": Lasso(),

                    "ElasticNet Regression": ElasticNet(),

                    "Bayesian Ridge Regression": BayesianRidge(),

                    "Decision Tree Regressor": DecisionTreeRegressor(
                        random_state=42
                    ),

                    "Random Forest Regressor": RandomForestRegressor(
                        n_estimators=150,
                        random_state=42
                    ),

                    "Extra Trees Regressor": ExtraTreesRegressor(
                        n_estimators=150,
                        random_state=42
                    ),

                    "Gradient Boosting Regressor": GradientBoostingRegressor(
                        random_state=42
                    ),

                    "AdaBoost Regressor": AdaBoostRegressor(
                        random_state=42
                    ),

                    "K-Nearest Neighbors Regressor": KNeighborsRegressor(
                        n_neighbors=5
                    ),

                    "Support Vector Regressor": SVR(),

                    "Huber Regressor": HuberRegressor(
                        max_iter=1000
                    ),

                    "SGD Regressor": SGDRegressor(
                        max_iter=2000,
                        random_state=42
                    ),

                    "Passive Aggressive Regressor": PassiveAggressiveRegressor(
                        max_iter=2000,
                        random_state=42
                    ),

                    "Histogram Gradient Boosting": HistGradientBoostingRegressor(
                        random_state=42
                    )
                }

                if XGBOOST_AVAILABLE:

                    models["XGBoost Regressor"] = XGBRegressor(
                        n_estimators=100,
                        max_depth=5,
                        learning_rate=0.1,
                        random_state=42
                    )

                best_score = -float("inf")
                best_model = None
                best_name = None
                best_metrics = {}

                # ======================================
                # TRAIN AND EVALUATE ALL REGRESSORS
                # ======================================

                for name, algorithm in models.items():

                    try:

                        pipeline = Pipeline([
                            ("preprocessor", create_preprocessor(X_train)),
                            ("model", algorithm)
                        ])

                        pipeline.fit(X_train, y_train)

                        train_predictions = pipeline.predict(X_train)
                        test_predictions = pipeline.predict(X_test)

                        train_r2 = r2_score(
                            y_train,
                            train_predictions
                        )

                        test_r2 = r2_score(
                            y_test,
                            test_predictions
                        )

                        train_mae = mean_absolute_error(
                            y_train,
                            train_predictions
                        )

                        test_mae = mean_absolute_error(
                            y_test,
                            test_predictions
                        )

                        train_mse = mean_squared_error(
                            y_train,
                            train_predictions
                        )

                        test_mse = mean_squared_error(
                            y_test,
                            test_predictions
                        )

                        train_rmse = float(np.sqrt(train_mse))
                        test_rmse = float(np.sqrt(test_mse))

                        model_results.append({
                            "model": name,

                            "train_r2_score": round(
                                train_r2, 4
                            ),

                            "test_r2_score": round(
                                test_r2, 4
                            ),

                            "train_mae": round(
                                train_mae, 4
                            ),

                            "test_mae": round(
                                test_mae, 4
                            ),

                            "train_mse": round(
                                train_mse, 4
                            ),

                            "test_mse": round(
                                test_mse, 4
                            ),

                            "train_rmse": round(
                                train_rmse, 4
                            ),

                            "test_rmse": round(
                                test_rmse, 4
                            )
                        })

                        if np.isfinite(test_r2) and test_r2 > best_score:

                            best_score = test_r2
                            best_model = pipeline
                            best_name = name

                            best_metrics = {
                                "r2_score": round(
                                    test_r2, 4
                                ),

                                "train_r2_score": round(
                                    train_r2, 4
                                ),

                                "mae": round(
                                    test_mae, 4
                                ),

                                "mse": round(
                                    test_mse, 4
                                ),

                                "rmse": round(
                                    test_rmse, 4
                                )
                            }

                    except Exception as model_error:

                        print(
                            "REGRESSION MODEL ERROR:",
                            name,
                            repr(model_error)
                        )

                if best_model is None:
                    raise ValueError(
                        "All regression models failed or produced an invalid R2 score."
                    )

                score = best_score
                metric_name = "R2 Score"

        # ==============================================
        # ANOMALY DETECTION
        # ==============================================

        else:

            X = df.copy()

            preprocessor = create_preprocessor(X)

            anomaly_model = Pipeline([
                ("preprocessor", preprocessor),
                ("model", IsolationForest(
                    contamination="auto",
                    random_state=42,
                    n_estimators=150
                ))
            ])

            anomaly_model.fit(X)

            predictions = anomaly_model.predict(X)

            anomaly_count = int(
                np.sum(predictions == -1)
            )

            normal_count = int(
                np.sum(predictions == 1)
            )

            anomaly_percentage = (
                anomaly_count / len(predictions)
            ) * 100

            best_model = anomaly_model
            best_name = "Isolation Forest"

            score = anomaly_percentage
            metric_name = "Anomaly Percentage"

            best_metrics = {
                "total_records": int(len(df)),

                "normal_records": normal_count,

                "anomaly_records": anomaly_count,

                "anomaly_percentage": round(
                    anomaly_percentage, 2
                )
            }

            result_df = df.copy()

            result_df["Anomaly_Result"] = [
                "Anomaly" if value == -1 else "Normal"
                for value in predictions
            ]

            anomaly_result_path = os.path.join(
                UPLOAD_FOLDER,
                "anomaly_results_"
                + uuid.uuid4().hex[:8]
                + ".csv"
            )

            result_df.to_csv(
                anomaly_result_path,
                index=False
            )

            session["anomaly_result_path"] = anomaly_result_path

        # ==============================================
        # SAVE TRAINED MODEL
        # ==============================================

        model_filename = (
            "model_user_"
            + str(session["user_id"])
            + "_"
            + uuid.uuid4().hex[:8]
            + ".joblib"
        )

        model_path = os.path.join(
            MODEL_FOLDER,
            model_filename
        )

        model_bundle = {
            "model": best_model,
            "problem_type": problem_type,
            "model_name": best_name,
            "features": X.columns.tolist()
        }

        joblib.dump(model_bundle, model_path)

        # ==============================================
        # SAVE SESSION INFORMATION
        # ==============================================

        session["model_path"] = model_path
        session["best_model"] = best_name
        session["problem_type"] = problem_type
        session["model_metrics"] = best_metrics
        session["model_score"] = float(score)
        session["metric_name"] = metric_name
        session["feature_columns"] = X.columns.tolist()

        # ==============================================
        # SAVE PROJECT TO DATABASE
        # ==============================================

        try:

            save_project_to_database(
                project_name=problem_type.title() + " Project",
                dataset_name=session.get(
                    "dataset_name",
                    "Dataset"
                ),
                file_path=dataset_path,
                total_rows=len(df),
                total_columns=len(df.columns),
                problem_type=problem_type,
                selected_model=best_name,
                model_path=model_path,
                score=score,
                status="Completed",
                processed_path=session.get("processed_path")
            )

            flash(
                "Model trained and project saved successfully!",
                "success"
            )

        except Exception as database_error:

            print(
                "DATABASE PROJECT SAVE ERROR:",
                repr(database_error)
            )

            flash(
                "Model trained, but project saving failed. "
                "Check the terminal and database foreign key.",
                "warning"
            )

        return render_template(
            "workspace.html",
            training_completed=True,
            best_model=best_name,
            problem_type=problem_type.title(),
            metrics=best_metrics,
            model_comparison=model_results,
            score=round(float(score), 4),
            metric_name=metric_name
        )

    except Exception as error:

        print("TRAINING ERROR:", repr(error))

        flash(str(error), "danger")

        return redirect(url_for("workspace"))


# ==================================================
# DOWNLOAD ANOMALY RESULTS
# ==================================================

@app.route("/download_anomaly_results")
@login_required
def download_anomaly_results():

    path = session.get("anomaly_result_path")

    if not path or not os.path.exists(path):
        flash("No anomaly results available.", "warning")
        return redirect(url_for("workspace"))

    return send_file(
        path,
        as_attachment=True,
        download_name="anomaly_results.csv"
    )


# ==================================================
# UPDATED PREDICTION CENTER
# ==================================================

@app.route("/prediction", methods=["GET", "POST"])
@login_required
def prediction():

    model_path = session.get("model_path")

    if not model_path or not os.path.exists(model_path):
        flash("Please train a model first.", "warning")
        return redirect(url_for("workspace"))

    try:

        # Load saved model bundle
        bundle = joblib.load(model_path)

        model = bundle["model"]
        problem_type = bundle["problem_type"]
        features = bundle["features"]

        algorithm = bundle.get(
            "model_name",
            "Trained Machine Learning Model"
        )

        # Load the same dataset used for training
        df = clean_dataset(
            get_training_dataset_from_session()
        )

        # Determine numeric columns from original training features
        numeric_columns = []

        for feature in features:

            if feature in df.columns:

                if pd.api.types.is_numeric_dtype(df[feature]):
                    numeric_columns.append(feature)

        # Determine target column
        if problem_type.lower() == "anomaly detection":

            target_column = "Not required"

        else:

            target_column = (
                str(df.columns[-1])
                if len(df.columns) > 0
                else "Not available"
            )

        prediction_result = None
        probabilities = []

        # PROCESS PREDICTION FORM
        if request.method == "POST":

            input_data = {}

            for feature in features:

                value = request.form.get(
                    feature,
                    ""
                ).strip()

                if value == "":
                    raise ValueError(
                        "Please enter a value for " + feature
                    )

                if feature in numeric_columns:

                    try:

                        input_data[feature] = float(value)

                    except ValueError:

                        raise ValueError(
                            feature + " must contain a numeric value."
                        )

                else:

                    input_data[feature] = value

            # Maintain exact training feature order
            input_df = pd.DataFrame(
                [input_data],
                columns=features
            )

            # Generate prediction
            result = model.predict(input_df)[0]

            if problem_type.lower() == "anomaly detection":

                if int(result) == -1:
                    prediction_result = "Anomaly Detected"
                else:
                    prediction_result = "Normal Data"

            else:

                prediction_result = str(result)

                # CLASSIFICATION PROBABILITIES
                if (
                    problem_type.lower() == "classification"
                    and hasattr(model, "predict_proba")
                ):

                    probability_values = model.predict_proba(
                        input_df
                    )[0]

                    # Get class labels from the final estimator
                    if hasattr(model, "named_steps"):

                        final_estimator = model.named_steps.get(
                            "model"
                        )

                    else:

                        final_estimator = model

                    if (
                        final_estimator is not None
                        and hasattr(final_estimator, "classes_")
                    ):

                        class_names = final_estimator.classes_

                        probabilities = [
                            {
                                "class": str(class_names[i]),
                                "probability": round(
                                    float(probability_values[i]) * 100,
                                    2
                                )
                            }
                            for i in range(len(class_names))
                        ]

        # SEND ALL REQUIRED VALUES TO HTML
        return render_template(
            "prediction.html",
            trained=True,
            algorithm=algorithm,
            problem_type=problem_type.title(),
            target_column=target_column,
            feature_columns=features,
            numeric_columns=numeric_columns,
            prediction_result=prediction_result,
            probabilities=probabilities
        )

    except Exception as error:

        print("PREDICTION ERROR:", repr(error))

        flash(
            "Prediction error: " + str(error),
            "danger"
        )

        return redirect(url_for("workspace"))


# ==================================================
# PROFILE
# ==================================================

@app.route("/profile")
@login_required
def profile():

    connection = get_db_connection()
    cursor = connection.cursor()

    user = None

    try:

        cursor.execute(
            """
            SELECT user_id, full_name, email, created_at
            FROM dbo.users
            WHERE user_id = ?
            """,
            (session["user_id"],)
        )

        user = cursor.fetchone()

    except Exception as error:

        print("PROFILE ERROR:", repr(error))

    finally:

        cursor.close()
        connection.close()

    return render_template(
        "profile.html",
        user=user
    )


# ==================================================
# ABOUT
# ==================================================

@app.route("/about")
def about():

    return render_template("about.html")


# ==================================================
# ERROR HANDLERS
# ==================================================

@app.errorhandler(404)
def page_not_found(error):

    return "Page not found.", 404


@app.errorhandler(413)
def file_too_large(error):

    flash("File size exceeds the 50 MB limit.", "danger")

    return redirect(url_for("workspace"))


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
