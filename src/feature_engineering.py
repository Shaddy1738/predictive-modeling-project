def create_interaction_features(df):
    # Example: Create interaction terms between features
    df['income_debt_ratio'] = df['income'] / df['debt']
    return df

def bin_numerical_features(df, feature, bins, labels):
    # Example: Bin a numerical feature into categorical bins
    df[feature + '_binned'] = pd.cut(df[feature], bins=bins, labels=labels)
    return df

def create_polynomial_features(df, feature, degree):
    # Example: Create polynomial features
    poly_features = pd.DataFrame()
    for d in range(1, degree + 1):
        poly_features[f'{feature}_poly_{d}'] = df[feature] ** d
    return pd.concat([df, poly_features], axis=1)

def feature_engineering(df):
    # Apply feature engineering techniques
    df = create_interaction_features(df)
    df = bin_numerical_features(df, 'age', bins=[0, 25, 35, 45, 55, 65, 100], labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])
    df = create_polynomial_features(df, 'income', degree=2)
    return df