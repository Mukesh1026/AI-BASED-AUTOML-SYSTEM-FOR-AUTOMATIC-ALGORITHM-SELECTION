def detect_problem_type(df):

    target = df.iloc[:, -1]

    if target.dtype == "object":
        return "Classification"

    unique_values = target.nunique()

    if unique_values < 20:
        return "Classification"
    else:
        return "Regression"