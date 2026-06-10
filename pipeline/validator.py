# pipeline/validator.py

from typing import Optional, Union
from pydantic import BaseModel, field_validator


class EducationEntry(BaseModel):
    degree:          Optional[str] = None
    institution:     Optional[str] = None
    field_of_study:  Optional[str] = None
    graduation_year: Optional[str] = None
    cgpa:            Optional[str] = None

    # LLM often returns years as integers (2023) and cgpa as floats (8.5)
    # These validators convert them to strings automatically
    @field_validator("graduation_year", "cgpa", mode="before")
    @classmethod
    def coerce_to_str(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, str):
            v = v.strip()
            return v if v and v.lower() not in ("null", "none", "n/a", "") else None
        return str(v)


class ExperienceEntry(BaseModel):
    job_title:    Optional[str]       = None
    company_name: Optional[str]       = None
    start_date:   Optional[str]       = None
    end_date:     Optional[str]       = None
    description:  Optional[list[str]] = None

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def coerce_dates(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return str(int(v))
        if isinstance(v, str):
            v = v.strip()
            return v if v and v.lower() not in ("null", "none", "n/a", "") else None
        return str(v)

    @field_validator("description", mode="before")
    @classmethod
    def coerce_description(cls, v):
        if not v:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        if isinstance(v, list):
            return [str(i).strip() for i in v if i and str(i).strip()]
        return []


class ProjectEntry(BaseModel):
    project_name:      Optional[str] = None
    description:       Optional[str] = None
    technologies_used: Optional[str] = None

    @field_validator("description", "technologies_used", "project_name", mode="before")
    @classmethod
    def coerce_project_fields(cls, v):
        if v is None:
            return None
        if isinstance(v, list):
            # LLM sometimes returns description as a list of strings
            return " ".join(str(i) for i in v if i) or None
        if isinstance(v, (int, float)):
            return str(v)
        v = str(v).strip()
        return v if v and v.lower() not in ("null","none","n/a","") else None


class CertificationEntry(BaseModel):
    certification_name:   Optional[str] = None
    issuing_organization: Optional[str] = None
    issue_date:           Optional[str] = None

    @field_validator("issue_date", mode="before")
    @classmethod
    def coerce_issue_date(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return str(int(v))
        if isinstance(v, str):
            v = v.strip()
            return v if v and v.lower() not in ("null", "none", "n/a", "") else None
        return str(v)


class ResumeData(BaseModel):
    full_name:    Optional[str] = None
    email:        Optional[str] = None
    phone:        Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url:   Optional[str] = None
    location:     Optional[str] = None
    summary:      Optional[str] = None

    skills:         list[str]                = []
    education:      list[EducationEntry]     = []
    experience:     list[ExperienceEntry]    = []
    projects:       list[ProjectEntry]       = []
    certifications: list[CertificationEntry] = []

    @field_validator("email", mode="before")
    @classmethod
    def clean_email(cls, v):
        if not v:
            return None
        v = str(v).strip().lower()
        return v if v not in ("null", "none", "n/a", "not provided", "") else None

    @field_validator("phone", "full_name", "location", "linkedin_url",
                     "github_url", "summary", mode="before")
    @classmethod
    def clean_str_fields(cls, v):
        if not v:
            return None
        if isinstance(v, (int, float)):
            return str(v)
        v = str(v).strip()
        return v if v and v.lower() not in ("null", "none", "n/a", "not provided", "") else None

    @field_validator("skills", mode="before")
    @classmethod
    def clean_skills(cls, v):
        if not v:
            return []
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        if isinstance(v, list):
            return [str(s).strip() for s in v if s and str(s).strip()]
        return []

    def confidence_score(self) -> float:
        filled = sum([
            bool(self.full_name),
            bool(self.email),
            bool(self.phone),
            bool(self.location),
            bool(self.skills),
            bool(self.education),
            bool(self.experience),
            bool(self.summary),
        ])
        return round(filled / 8, 2)