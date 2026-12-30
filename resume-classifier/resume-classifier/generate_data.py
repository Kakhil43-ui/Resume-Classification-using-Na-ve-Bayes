"""Builds a synthetic, labelled resume dataset (no real personal data)."""
import random
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"

# category -> (job titles, skills, typical tasks)
ROLES = {
    "Data Science": ("data scientist,ml engineer,data analyst",
        "python,pandas,scikit-learn,machine learning,statistics,deep learning,tensorflow,sql,nlp,data visualization",
        "built churn prediction models,ran A/B tests,engineered model features,presented insights from large datasets"),
    "Web Development": ("web developer,frontend engineer,full stack developer",
        "javascript,react,html,css,node.js,typescript,rest api,mongodb,git,sql",
        "built responsive websites,developed reusable UI components,integrated payment APIs,improved page load speed"),
    "DevOps": ("devops engineer,cloud engineer,site reliability engineer",
        "docker,kubernetes,aws,terraform,jenkins,linux,ci/cd,monitoring,python,git",
        "automated deployment pipelines,managed cloud infrastructure,reduced downtime,set up alerting"),
    "HR": ("hr executive,recruiter,talent acquisition specialist",
        "recruitment,onboarding,payroll,employee engagement,performance appraisal,labor law,interviewing,communication,excel,hris",
        "screened candidates,organised training programs,resolved employee grievances,drafted HR policies"),
    "Finance": ("financial analyst,accountant,audit associate",
        "accounting,financial modeling,budgeting,taxation,auditing,tally,excel,forecasting,sql,reporting",
        "prepared monthly financial statements,reconciled accounts,analysed budget variances,supported annual audits"),
    "Marketing": ("marketing executive,digital marketer,content strategist",
        "seo,social media,google analytics,content writing,email campaigns,branding,market research,copywriting,excel,communication",
        "grew organic traffic,planned ad campaigns,managed brand accounts,tracked conversion rates"),
}
SHARED = "teamwork,communication,problem solving,microsoft office,time management,leadership,excel,git".split(",")


def make_resume(rng, category):
    titles, skills, tasks = (s.split(",") for s in ROLES[category])
    own = rng.sample(skills, rng.randint(3, 6))
    # Cross-domain noise so the classes overlap, as real resumes do
    other = rng.choice([c for c in ROLES if c != category])
    noise = rng.sample(ROLES[other][1].split(","), rng.randint(0, 3))
    mix = own + noise + rng.sample(SHARED, 3)
    rng.shuffle(mix)
    return (f"Objective: seeking a role as {rng.choice(titles)}. "
            f"Experience: {rng.randint(0, 8)} years. {'. '.join(rng.sample(tasks, 2))}. "
            f"Skills: {', '.join(mix)}.")


def build(per_class=150, seed=42):
    rng = random.Random(seed)
    DATA.mkdir(exist_ok=True)
    rows = [(make_resume(rng, c), c) for c in ROLES for _ in range(per_class)]
    pd.DataFrame(rows, columns=["resume", "category"]).to_csv(DATA / "resumes.csv", index=False)
    (DATA / "sample_resume.txt").write_text(
        "Aspiring data scientist. Built a house price model with Python, pandas and scikit-learn. "
        "Comfortable with SQL, statistics and data visualization. Internship analysing sales datasets.")


if __name__ == "__main__":
    build()
    print("Wrote", DATA)
