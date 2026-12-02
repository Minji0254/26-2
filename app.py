from datetime import date, datetime, time
import math
from pathlib import Path
import sys

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).parent / "model.joblib"


def ask_non_empty(prompt: str) -> str:
    """비어 있지 않은 문자열을 입력받습니다."""
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("입력값을 비워 둘 수 없습니다. 다시 입력해 주세요.")


def ask_number(prompt: str, minimum: float = 0) -> float:
    """최솟값 이상의 숫자를 입력받습니다."""
    while True:
        try:
            value = float(input(prompt).strip())
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue

        if not math.isfinite(value):
            print("유효한 숫자를 입력해 주세요.")
            continue
        if value < minimum:
            print(f"{minimum} 이상의 값을 입력해 주세요.")
            continue
        return value


def ask_integer(prompt: str, minimum: int = 0) -> int:
    """최솟값 이상의 정수를 입력받습니다."""
    while True:
        try:
            value = int(input(prompt).strip())
        except ValueError:
            print("정수를 입력해 주세요.")
            continue

        if value < minimum:
            print(f"{minimum} 이상의 값을 입력해 주세요.")
            continue
        return value


def ask_elapsed_hours() -> float:
    """마지막 복습 날짜 또는 경과 시간으로부터 지난 시간을 계산합니다."""
    while True:
        print("\n마지막 복습 시점을 어떻게 입력하시겠어요?")
        print("1. 마지막 복습 날짜 입력 (YYYY-MM-DD)")
        print("2. 경과 시간 입력 (시간 단위)")
        choice = input("1 또는 2를 선택하세요: ").strip()

        if choice == "1":
            date_text = input("마지막 복습 날짜: ").strip()
            try:
                review_date = date.fromisoformat(date_text)
            except ValueError:
                print("날짜를 YYYY-MM-DD 형식으로 입력해 주세요.")
                continue

            now = datetime.now()
            if review_date > now.date():
                print("미래 날짜는 입력할 수 없습니다.")
                continue

            review_time = datetime.combine(review_date, time.min)
            return (now - review_time).total_seconds() / 3600

        if choice == "2":
            return ask_number("마지막 복습 후 몇 시간이 지났나요? ")

        print("1 또는 2를 선택해 주세요.")


def ask_previous_result() -> int:
    """이전 복습에서 정답을 맞혔는지 1 또는 0으로 반환합니다."""
    while True:
        answer = input("직전 복습에서 핵심 내용을 막힘없이 떠올렸나요? (예/아니요): ")
        answer = answer.strip().lower()
        if answer in {"예", "네", "yes", "y", "1"}:
            return 1
        if answer in {"아니요", "아니오", "아니", "no", "n", "0"}:
            return 0
        print("‘예’ 또는 ‘아니요’로 입력해 주세요.")


def ask_difficulty() -> int:
    """모델 학습 데이터와 같은 범위인 1~5의 난이도를 입력받습니다."""
    while True:
        difficulty = ask_integer("난이도 (1~5): ", minimum=1)
        if difficulty <= 5:
            return difficulty
        print("난이도는 1부터 5까지 입력해 주세요.")


def collect_unit_data(label: str = "") -> dict:
    """한 단원의 입력 정보를 모아 딕셔너리로 돌려줍니다."""
    if label:
        print(f"\n--- {label} ---")

    subject = ask_non_empty("과목명: ")
    topic = ask_non_empty("단원명: ")
    hours_since_last = ask_elapsed_hours()
    review_count = ask_integer("누적 복습 횟수: ")
    difficulty = ask_difficulty()
    prev_correct = ask_previous_result()

    return {
        "subject": subject,
        "topic": topic,
        "hours_since_last": hours_since_last,
        "review_count": review_count,
        "difficulty": difficulty,
        "prev_correct": prev_correct,
    }


def predict_retention(model, unit: dict) -> float:
    """한 단원의 정보를 학습된 모델에 넣고 예상 기억률을 반환합니다."""
    # 입력 열의 이름과 순서는 train.py에서 사용한 데이터와 맞춥니다.
    features = pd.DataFrame(
        [
            {
                "hours_since_last": unit["hours_since_last"],
                "review_count": unit["review_count"],
                "difficulty": unit["difficulty"],
                "prev_correct": unit["prev_correct"],
            }
        ]
    )
    predicted_rate = float(model.predict(features)[0])
    # 회귀 모델이 0~100 범위를 벗어난 값을 내면 백분율 범위로 제한합니다.
    return max(0.0, min(100.0, predicted_rate))


def predict_memory_rate(model) -> None:
    """단원 정보를 입력받아 예상 기억률과 복습 위험도를 출력합니다."""
    print("\n--- 단원별 기억 유지율 예측 ---")
    unit = collect_unit_data()
    predicted_rate = predict_retention(model, unit)

    if predicted_rate <= 50:
        risk = "높음"
        advice = "가능한 한 빨리 이 단원을 복습하는 것이 좋습니다."
    elif predicted_rate <= 70:
        risk = "보통"
        advice = "가까운 시일 안에 이 단원을 복습하도록 계획해 보세요."
    else:
        risk = "낮음"
        advice = "기억 유지율이 양호합니다. 평소 복습 계획을 이어가세요."

    print("\n--- 예측 결과 ---")
    print(f"과목: {unit['subject']}")
    print(f"단원: {unit['topic']}")
    print(f"현재 예상 기억 유지율: {predicted_rate:.1f}%")
    print(f"복습 시급도(망각 위험): {risk}")
    print(advice)
    print("참고: 학습 데이터에 기반한 예상치이며 실제 기억률과 다를 수 있습니다.")


def allocate_review_minutes(units: list[dict], total_minutes: int) -> None:
    """우선순위에 따라 오늘 복습 시간을 단원별로 나눕니다."""
    # 기억률이 낮은 순, 난이도가 높은 순으로 정렬합니다.
    prioritized_units = sorted(
        units,
        key=lambda unit: (unit["predicted_rate"], -unit["difficulty"]),
    )

    # 망각 위험도와 난이도를 곱해 각 단원의 복습 시간 가중치를 계산합니다.
    weights = [
        (100 - unit["predicted_rate"]) * unit["difficulty"]
        for unit in prioritized_units
    ]
    total_weight = sum(weights)

    if total_weight == 0:
        # 모든 단원의 예상 기억률이 100%이면 위험도 가중치가 모두 0이므로 동일하게 나눕니다.
        print("모든 단원의 예상 기억률이 100%여서 복습 시간을 동일하게 배분합니다.")
        weights = [1] * len(prioritized_units)
        total_weight = len(prioritized_units)

    # 총 시간을 가중치 비율로 나눈 뒤, 남는 정수 분은 소수점이 큰 순서로 배정합니다.
    exact_shares = [
        total_minutes * weight / total_weight
        for weight in weights
    ]
    allocated_minutes = [int(share) for share in exact_shares]
    remaining_minutes = total_minutes - sum(allocated_minutes)
    remainder_order = sorted(
        range(len(prioritized_units)),
        key=lambda index: exact_shares[index] - allocated_minutes[index],
        reverse=True,
    )
    for index in remainder_order[:remaining_minutes]:
        allocated_minutes[index] += 1

    for unit, minutes in zip(prioritized_units, allocated_minutes):
        unit["allocated_minutes"] = minutes

    print(f"\n--- 오늘의 우선 복습 목록 (총 {total_minutes}분) ---")
    print("순위 | 과목 / 단원 | 예상 기억률 | 난이도 | 배정 시간")
    print("-" * 68)
    for rank, unit in enumerate(prioritized_units, start=1):
        allocated = unit["allocated_minutes"]
        print(
            f"{rank:>2}. {unit['subject']} / {unit['topic']} | "
            f"{unit['predicted_rate']:.1f}% | "
            f"{unit['difficulty']}/5 | {allocated}분"
        )

    print(
        "배정 기준: 단원 별 위험도와 난이도에 비례"
    )


def create_daily_review_plan(model) -> None:
    """여러 단원의 우선순위를 정하고 오늘의 복습 일정을 출력합니다."""
    print("\n--- 오늘의 우선 복습 목록 만들기 ---")
    total_minutes = ask_integer("오늘 확보 가능한 총 복습 시간(분): ", minimum=1)
    unit_count = ask_integer("복습할 과목·단원 수: ", minimum=1)

    units = []
    for index in range(1, unit_count + 1):
        unit = collect_unit_data(f"{index}/{unit_count}번째 단원 정보")
        unit["predicted_rate"] = predict_retention(model, unit)
        units.append(unit)

    allocate_review_minutes(units, total_minutes)
    print("참고: 기억률은 학습 데이터에 기반한 예상치이며 실제 기억률과 다를 수 있습니다.")


def collect_review_scenarios(days_until_exam: int) -> list[dict]:
    """시험 전 복습 시나리오를 입력받습니다. 0은 오늘, '없음'은 복습하지 않음입니다."""
    scenario_count = ask_integer("비교할 시나리오 수 (2개 이상): ", minimum=2)
    scenarios = []

    while len(scenarios) < scenario_count:
        scenario_number = len(scenarios) + 1
        value = input(
            f"{scenario_number}번째 시나리오 "
            f"(복습일: 0=오늘, 1 =내일, 2=모레 이후 또는 '없음'): "
        ).strip().lower()

        if value in {"없음", "복습 없음", "방치"}:
            review_day = None
            label = "복습 없이 방치"
        else:
            try:
                review_day = int(value)
            except ValueError:
                print("0 이상의 일수 또는 '없음'을 입력해 주세요.")
                continue

            if review_day < 0 or review_day >= days_until_exam:
                print(f"복습일은 0일부터 시험 전날({days_until_exam - 1}일 뒤)까지 입력해 주세요.")
                continue

            label = "오늘 복습" if review_day == 0 else f"{review_day}일 뒤 복습"

        if any(scenario["review_day"] == review_day for scenario in scenarios):
            print("이미 입력한 시나리오입니다. 다른 복습 시점을 입력해 주세요.")
            continue

        scenarios.append({"review_day": review_day, "label": label})

    return scenarios


def simulate_review_scenarios(model) -> None:
    """여러 복습 시나리오의 시험 당일 예상 기억률을 비교합니다."""
    print("\n--- 복습 시점별 기억 유지 비교 시뮬레이션 ---")
    unit = collect_unit_data()
    days_until_exam = ask_integer("시험일까지 남은 일수: ", minimum=1)
    scenarios = collect_review_scenarios(days_until_exam)

    results = []
    for scenario in scenarios:
        simulated_unit = unit.copy()
        review_day = scenario["review_day"]

        if review_day is None:
            # 복습하지 않으면 마지막 복습 이후 시간만 시험일까지 늘어납니다.
            simulated_unit["hours_since_last"] += days_until_exam * 24
        else:
            # 복습을 하면 복습 횟수를 늘리고, 정답을 맞힌 것으로 가정합니다.
            simulated_unit["hours_since_last"] = (days_until_exam - review_day) * 24
            simulated_unit["review_count"] += 1
            simulated_unit["prev_correct"] = 1

        results.append(
            {
                "label": scenario["label"],
                "predicted_rate": predict_retention(model, simulated_unit),
            }
        )

    no_review_result = next(
        (result for result in results if result["label"] == "복습 없이 방치"),
        None,
    )
    results.sort(key=lambda result: result["predicted_rate"], reverse=True)

    print(f"\n--- 시험일까지 {days_until_exam}일 남았을 때의 예상 결과 ---")
    print("시나리오 | 시험 당일 예상 기억 유지율 | 복습 없음 대비")
    print("-" * 64)
    for result in results:
        if no_review_result is None:
            difference = "-"
        else:
            change = result["predicted_rate"] - no_review_result["predicted_rate"]
            difference = f"{change:+.1f}%p"
        print(
            f"{result['label']} | {result['predicted_rate']:.1f}% | {difference}"
        )

    print(
        "가정: 시험 전 복습을 하면 복습 횟수가 1회 늘어나고, "
        "그 복습에서는 과목 핵심 내용을 막힘없이 떠올린 것으로 계산합니다."
    )
    print("참고: 학습 데이터에 기반한 예상치이며 실제 기억률과 다를 수 있습니다.")


def main() -> None:
    """명령줄 메뉴를 실행합니다."""
    if not MODEL_PATH.is_file():
        print(
            f"오류: 모델 파일을 찾을 수 없습니다: {MODEL_PATH}\n"
            "먼저 train.py를 실행해 모델을 만들어 주세요.",
            file=sys.stderr,
        )
        return

    model = joblib.load(MODEL_PATH)

    while True:
        print("\n=== 학습 도우미 ===")
        print("1. 단원별 기억 유지율 및 망각 위험 예측")
        print("2. 오늘의 우선 복습 목록 만들기")
        print("3. 복습 시점별 기억 유지 비교 시뮬레이션")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            predict_memory_rate(model)
        elif choice == "2":
            create_daily_review_plan(model)
        elif choice == "3":
            simulate_review_scenarios(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 메뉴 번호를 입력해 주세요 (1, 2, 3 또는 0).")


if __name__ == "__main__":
    main()