"""Derive features and summarize sleep and BMI groups."""

import numpy as np
import pandas as pd

from .preprocessing import clean_numeric_columns, detect_outliers
from .utils import track_rows, verify_merge


AGE_LABELS = ['18–29', '30–44', '45–59', '≥60']
AGE_BINS = [18, 30, 45, 60, np.inf]
SLEEP_BMI_GROUP_LABELS = {
    'neither': 'Không có đặc điểm nào',
    'short_only': 'Chỉ ngủ ít',
    'bmi_only': 'Chỉ BMI cao',
    'both': 'Cả ngủ ít và BMI cao',
}


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"blood_pressure_systolic", "blood_pressure_diastolic"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    result = data.copy()
    result["pulse_pressure"] = (
        result["blood_pressure_systolic"] - result["blood_pressure_diastolic"]
    )
    return result


def add_time_features(data: pd.DataFrame, date_column: str) -> pd.DataFrame:
    if date_column not in data.columns:
        raise ValueError(f"Missing date column: {date_column!r}")

    result = data.copy()
    dates = pd.to_datetime(result[date_column], errors="raise")
    result[f"{date_column}_year"] = dates.dt.year
    result[f"{date_column}_month"] = dates.dt.month
    result[f"{date_column}_day"] = dates.dt.day
    result[f"{date_column}_day_of_week"] = dates.dt.dayofweek
    return result


def prepare_sleep_bmi_data(raw: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = ['age', 'bmi', 'hours_sleep_per_night']
    required = ['patient_id', 'gender', *numeric_cols, 'diabetes_risk']
    work = raw[required]
    track_rows(raw, work, 'Câu 1 · Chọn cột',
               reason='Chỉ lấy sáu cột cần dùng, giữ đủ hồ sơ.')

    numeric = clean_numeric_columns(work, numeric_cols, placeholders=())
    clean = numeric.assign(
        gender=numeric['gender'].astype('string').str.strip(),
        diabetes_risk=numeric['diabetes_risk'].astype('string').str.strip(),
    )
    track_rows(numeric, clean, 'Câu 1 · Chuẩn hóa danh mục',
               reason='Bỏ khoảng trắng đầu/cuối ở giới và nhãn, giữ đủ hồ sơ.')

    checks = {
        'Các cột cần dùng phải có dữ liệu': clean.notna().all().all(),
        'ID và hồ sơ phải duy nhất': clean['patient_id'].is_unique and not raw.duplicated().any(),
        'Cần kiểm tra mã nghi thiếu -1 hoặc 999': not clean[numeric_cols].isin([-1, 999]).any().any(),
        'Tuổi phải là số nguyên từ 18 trở lên': (clean['age'].ge(18) & clean['age'].mod(1).eq(0)).all(),
        'BMI phải dương': clean['bmi'].gt(0).all(),
        'Giờ ngủ phải lớn hơn 0 và tối đa 24': (
            clean['hours_sleep_per_night'].between(0, 24, inclusive='right').all()
        ),
        'Giới phải thuộc Female, Male, Other': clean['gender'].isin(['Female', 'Male', 'Other']).all(),
        'Nhãn phải thuộc Low, Moderate, High': clean['diabetes_risk'].isin(['Low', 'Moderate', 'High']).all(),
    }
    failed_checks = [message for message, passed in checks.items() if not passed]
    if failed_checks:
        raise ValueError('Kiểm tra dữ liệu: ' + ' | '.join(failed_checks))

    unchanged = work.eq(clean) | (work.isna() & clean.isna())
    print(f'Cột cần dùng có {clean.isna().sum().sum()} ô thiếu và {(~unchanged).sum().sum()} ô đổi giá trị.')
    iqr_flags = detect_outliers(clean, ['bmi', 'hours_sleep_per_night'])
    print(f'Cờ IQR · BMI: {iqr_flags["bmi"].sum()}, giờ ngủ: {iqr_flags["hours_sleep_per_night"].sum()}.')
    print(f'Giữ cả {iqr_flags.any(axis=1).sum()} hồ sơ có ít nhất một cờ IQR.')
    return clean


def add_bmi_reference(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    q1_age = clean.assign(age_group=pd.cut(
        clean['age'], bins=AGE_BINS, labels=AGE_LABELS, right=False,
    ))
    track_rows(clean, q1_age, 'Câu 1 · Tạo nhóm tuổi',
               reason='Thêm nhóm tuổi cho từng hồ sơ, giữ đủ số dòng.')
    keys = ['age_group', 'gender']
    bmi_reference = (
        q1_age.groupby(keys, observed=True, as_index=False)
        .agg(reference_bmi=('bmi', 'median'), reference_n=('bmi', 'size'))
    )
    track_rows(q1_age, bmi_reference, 'D1 · Tạo bảng mốc BMI',
               reason='Mỗi dòng mới là một cặp tuổi–giới, đại diện cho nhiều hồ sơ.')
    assert bmi_reference['reference_n'].sum() == len(q1_age)
    q1, merge_report = verify_merge(
        q1_age, bmi_reference, on=keys, how='left', validate='many_to_one', step_name='D1 — Ghép mốc BMI',
    )
    assert merge_report['unmatched_left_rows'] == merge_report['unmatched_right_rows'] == 0
    assert len(q1) == len(clean) and q1['patient_id'].is_unique
    return q1, bmi_reference


def classify_sleep_bmi(q1: pd.DataFrame) -> pd.DataFrame:
    bmi_delta = q1['bmi'] - q1['reference_bmi']
    sleep_hours = q1['hours_sleep_per_night']
    short_sleep = sleep_hours.lt(7)
    print(f'Trung vị giờ ngủ: {sleep_hours.median():g} giờ.')
    high_bmi = bmi_delta.gt(0)
    combined_group = np.select(
        [short_sleep & high_bmi, short_sleep, high_bmi],
        ['both', 'short_only', 'bmi_only'],
        default='neither',
    )
    analysis = q1.assign(
        bmi_delta=bmi_delta, short_sleep=short_sleep, high_bmi=high_bmi,
        combined_group=pd.Categorical(combined_group, categories=list(SLEEP_BMI_GROUP_LABELS), ordered=True),
        is_high_risk=q1['diabetes_risk'].eq('High').astype(int),
    )
    track_rows(q1, analysis, 'D3 — Tạo biến và chia nhóm',
               reason='Thêm biến và gán nhóm cho mỗi hồ sơ, giữ đủ số dòng.')
    return analysis


def summarize_sleep_bmi(analysis: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    summary = (
        analysis.groupby('combined_group', observed=False)
        .agg(n=('is_high_risk', 'size'), high_n=('is_high_risk', 'sum'))
        .reindex(list(SLEEP_BMI_GROUP_LABELS))
    )
    track_rows(analysis, summary, 'Câu 1 · Tóm tắt theo nhóm',
               reason='Mỗi dòng mới là một nhóm, đại diện cho nhiều hồ sơ.')
    assert summary['n'].sum() == len(analysis), 'Mỗi hồ sơ phải thuộc đúng một nhóm.'
    assert summary['n'].gt(0).all(), 'Cần hồ sơ ở cả bốn nhóm để so sánh.'
    high_pct = (100 * summary['high_n'] / summary['n']).astype(float)
    summary['high_pct'] = high_pct
    summary['gap_pp'] = high_pct['both'] - high_pct
    overall_pct = 100 * float(analysis['is_high_risk'].mean())
    return summary, overall_pct
