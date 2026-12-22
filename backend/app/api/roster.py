"""Classes, subjects, students, enrolments, CSV imports, and consents routes."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import and_, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_current_principal,
    get_db,
    get_request_id,
    require_admin,
)
from backend.app.core.errors import AppError
from backend.app.db.models import (
    Consent,
    Enrolment,
    Exam,
    SchoolClass,
    Student,
    Subject,
    TeacherClass,
)
from backend.app.schemas.common import CursorPage, decode_cursor, encode_cursor
from backend.app.schemas.roster import (
    ClassCreateRequest,
    ClassResponse,
    ClassStudentEnrolRequest,
    ConsentCreateRequest,
    ConsentResponse,
    ConsentWithdrawRequest,
    EnrolmentPatchRequest,
    EnrolmentResponse,
    RosterImportRequest,
    RosterImportResponse,
    RosterImportRowResult,
    StudentCreateRequest,
    StudentResponse,
    SubjectCreateRequest,
    SubjectResponse,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import get_assigned_class_ids, verify_class_access
from shared.schemas import UserRole

router = APIRouter(tags=["roster"])


@router.get("/classes", response_model=CursorPage[ClassResponse])
async def list_classes(
    term: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[ClassResponse]:
    stmt = select(SchoolClass).where(SchoolClass.school_id == principal.school_id)
    if term is not None and term.strip():
        stmt = stmt.where(SchoolClass.term == term.strip())
    if principal.role != UserRole.SCHOOL_ADMIN:
        assigned = await get_assigned_class_ids(
            db, school_id=principal.school_id, teacher_id=principal.teacher_id
        )
        if not assigned:
            return CursorPage(items=[], next_cursor=None)
        stmt = stmt.where(SchoolClass.id.in_(assigned))

    if cursor:
        ts, cid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                SchoolClass.created_at > ts,
                and_(SchoolClass.created_at == ts, SchoolClass.id > cid),
            )
        )
    stmt = stmt.order_by(SchoolClass.created_at.asc(), SchoolClass.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = encode_cursor(page[-1].created_at, page[-1].id) if has_more and page else None
    return CursorPage(
        items=[
            ClassResponse(
                id=c.id,
                school_id=c.school_id,
                name=c.name,
                division=c.division,
                term=c.term,
                academic_year=c.academic_year,
                is_active=c.is_active,
                created_at=c.created_at,
            )
            for c in page
        ],
        next_cursor=next_cursor,
    )


@router.post("/classes", response_model=ClassResponse, status_code=status.HTTP_201_CREATED)
async def create_class(
    payload: ClassCreateRequest,
    principal: Principal = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ClassResponse:
    sc = SchoolClass(
        school_id=principal.school_id,
        name=payload.name.strip(),
        division=payload.division.strip(),
        term=payload.term.strip(),
        academic_year=payload.academic_year.strip(),
        is_active=True,
    )
    db.add(sc)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(409, "CLASS_EXISTS", "Class already exists for this division and term.") from exc

    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="CLASS_CREATE",
        resource_type="classes",
        resource_id=sc.id,
        request_id=request_id,
    )
    await db.commit()
    return ClassResponse(
        id=sc.id,
        school_id=sc.school_id,
        name=sc.name,
        division=sc.division,
        term=sc.term,
        academic_year=sc.academic_year,
        is_active=sc.is_active,
        created_at=sc.created_at,
    )


@router.get("/subjects", response_model=CursorPage[SubjectResponse])
async def list_subjects(
    class_id: UUID | None = Query(default=None),
    term: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[SubjectResponse]:
    stmt = select(Subject).where(Subject.school_id == principal.school_id)
    term_clean = term.strip() if term is not None and term.strip() else None
    if class_id is not None or term_clean is not None:
        if class_id is not None:
            await verify_class_access(
                db,
                school_id=principal.school_id,
                teacher=principal.teacher,
                class_id=class_id,
                allow_admin=True,
            )
        tc_sub = (
            select(TeacherClass.subject_id)
            .join(
                SchoolClass,
                (SchoolClass.school_id == TeacherClass.school_id)
                & (SchoolClass.id == TeacherClass.class_id),
            )
            .where(TeacherClass.school_id == principal.school_id)
        )
        ex_sub = (
            select(Exam.subject_id)
            .join(
                SchoolClass,
                (SchoolClass.school_id == Exam.school_id)
                & (SchoolClass.id == Exam.class_id),
            )
            .where(Exam.school_id == principal.school_id)
        )
        if principal.role != UserRole.SCHOOL_ADMIN:
            assigned = await get_assigned_class_ids(
                db, school_id=principal.school_id, teacher_id=principal.teacher_id
            )
            if not assigned:
                return CursorPage(items=[], next_cursor=None)
            tc_sub = tc_sub.where(TeacherClass.class_id.in_(assigned))
            ex_sub = ex_sub.where(Exam.class_id.in_(assigned))
        if class_id is not None:
            tc_sub = tc_sub.where(TeacherClass.class_id == class_id)
            ex_sub = ex_sub.where(Exam.class_id == class_id)
        if term_clean is not None:
            tc_sub = tc_sub.where(SchoolClass.term == term_clean)
            ex_sub = ex_sub.where(SchoolClass.term == term_clean)
        stmt = stmt.where(or_(Subject.id.in_(tc_sub), Subject.id.in_(ex_sub)))
    if cursor:
        ts, sid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Subject.created_at > ts,
                and_(Subject.created_at == ts, Subject.id > sid),
            )
        )
    stmt = stmt.order_by(Subject.created_at.asc(), Subject.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = encode_cursor(page[-1].created_at, page[-1].id) if has_more and page else None
    return CursorPage(
        items=[
            SubjectResponse(
                id=s.id,
                school_id=s.school_id,
                code=s.code,
                name=s.name,
                created_at=s.created_at,
            )
            for s in page
        ],
        next_cursor=next_cursor,
    )


@router.post("/subjects", response_model=SubjectResponse, status_code=status.HTTP_201_CREATED)
async def create_subject(
    payload: SubjectCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> SubjectResponse:
    if principal.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "FORBIDDEN", "Only school admins can create subjects.")
    subj = Subject(
        school_id=principal.school_id,
        code=payload.code.strip(),
        name=payload.name.strip(),
    )
    db.add(subj)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(409, "SUBJECT_EXISTS", "Subject code already exists.") from exc

    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="SUBJECT_CREATE",
        resource_type="subjects",
        resource_id=subj.id,
        request_id=request_id,
    )
    await db.commit()
    return SubjectResponse(
        id=subj.id,
        school_id=subj.school_id,
        code=subj.code,
        name=subj.name,
        created_at=subj.created_at,
    )


@router.get("/students", response_model=CursorPage[StudentResponse])
async def list_students(
    class_id: UUID | None = Query(default=None),
    term: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[StudentResponse]:
    stmt = select(Student).where(Student.school_id == principal.school_id)
    term_clean = term.strip() if term is not None and term.strip() else None
    assigned: list[UUID] | None = None
    if principal.role != UserRole.SCHOOL_ADMIN:
        assigned = await get_assigned_class_ids(
            db, school_id=principal.school_id, teacher_id=principal.teacher_id
        )
        if not assigned:
            return CursorPage(items=[], next_cursor=None)
    if class_id is not None:
        await verify_class_access(
            db,
            school_id=principal.school_id,
            teacher=principal.teacher,
            class_id=class_id,
            allow_admin=True,
        )
    if assigned is not None or class_id is not None or term_clean is not None:
        enrolled_student_ids = select(Enrolment.student_id).where(
            Enrolment.school_id == principal.school_id
        )
        if assigned is not None:
            enrolled_student_ids = enrolled_student_ids.where(Enrolment.class_id.in_(assigned))
        if class_id is not None:
            enrolled_student_ids = enrolled_student_ids.where(Enrolment.class_id == class_id)
        if term_clean is not None:
            enrolled_student_ids = enrolled_student_ids.where(Enrolment.term == term_clean)
        stmt = stmt.where(Student.id.in_(enrolled_student_ids))

    if cursor:
        ts, sid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Student.created_at > ts,
                and_(Student.created_at == ts, Student.id > sid),
            )
        )
    stmt = stmt.order_by(Student.created_at.asc(), Student.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = encode_cursor(page[-1].created_at, page[-1].id) if has_more and page else None
    return CursorPage(
        items=[
            StudentResponse(
                id=s.id,
                school_id=s.school_id,
                display_name=s.display_name,
                school_record_id=s.school_record_id,
                is_active=s.is_active,
                created_at=s.created_at,
            )
            for s in page
        ],
        next_cursor=next_cursor,
    )


@router.post("/students", response_model=StudentResponse, status_code=status.HTTP_201_CREATED)
async def create_student(
    payload: StudentCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> StudentResponse:
    if principal.role != UserRole.SCHOOL_ADMIN:
        assigned = await get_assigned_class_ids(
            db, school_id=principal.school_id, teacher_id=principal.teacher_id
        )
        if not assigned:
            raise AppError(403, "FORBIDDEN", "No assigned classes.")
    st = Student(
        school_id=principal.school_id,
        display_name=payload.display_name.strip(),
        school_record_id=payload.school_record_id.strip(),
        is_active=True,
    )
    db.add(st)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(409, "STUDENT_EXISTS", "Student school_record_id already exists.") from exc

    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="STUDENT_CREATE",
        resource_type="students",
        resource_id=st.id,
        request_id=request_id,
    )
    await db.commit()
    return StudentResponse(
        id=st.id,
        school_id=st.school_id,
        display_name=st.display_name,
        school_record_id=st.school_record_id,
        is_active=st.is_active,
        created_at=st.created_at,
    )


@router.get("/classes/{class_id}/students", response_model=CursorPage[EnrolmentResponse])
async def list_class_students(
    class_id: UUID,
    term: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[EnrolmentResponse]:
    await verify_class_access(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=class_id,
        allow_admin=False,
    )
    stmt = (
        select(Enrolment, Student)
        .join(
            Student,
            (Student.school_id == Enrolment.school_id) & (Student.id == Enrolment.student_id),
        )
        .where(
            Enrolment.school_id == principal.school_id,
            Enrolment.class_id == class_id,
        )
    )
    if term is not None and term.strip():
        stmt = stmt.where(Enrolment.term == term.strip())
    if cursor:
        ts, eid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Enrolment.created_at > ts,
                and_(Enrolment.created_at == ts, Enrolment.id > eid),
            )
        )
    stmt = stmt.order_by(Enrolment.created_at.asc(), Enrolment.id.asc()).limit(limit + 1)
    rows = list((await db.execute(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = (
        encode_cursor(page[-1][0].created_at, page[-1][0].id) if has_more and page else None
    )
    return CursorPage(
        items=[
            EnrolmentResponse(
                id=e.id,
                school_id=e.school_id,
                student_id=e.student_id,
                class_id=e.class_id,
                term=e.term,
                roll_number=e.roll_number,
                status=e.status,
                display_name=st.display_name,
                school_record_id=st.school_record_id,
                started_at=e.started_at,
                ended_at=e.ended_at,
                created_at=e.created_at,
            )
            for e, st in page
        ],
        next_cursor=next_cursor,
    )


@router.post(
    "/classes/{class_id}/students",
    response_model=EnrolmentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def enrol_student_in_class(
    class_id: UUID,
    payload: ClassStudentEnrolRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> EnrolmentResponse:
    sc = await verify_class_access(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=class_id,
        allow_admin=False,
    )
    term = (payload.term or sc.term).strip()
    if payload.student_id is not None:
        st = await db.scalar(
            select(Student).where(
                Student.school_id == principal.school_id,
                Student.id == payload.student_id,
            )
        )
        if st is None:
            raise AppError(404, "STUDENT_NOT_FOUND", "Student not found.")
    else:
        if not payload.display_name or not payload.school_record_id:
            raise AppError(
                422,
                "VALIDATION_ERROR",
                "Provide student_id or both display_name and school_record_id.",
            )
        st = await db.scalar(
            select(Student).where(
                Student.school_id == principal.school_id,
                Student.school_record_id == payload.school_record_id.strip(),
            )
        )
        if st is None:
            st = Student(
                school_id=principal.school_id,
                display_name=payload.display_name.strip(),
                school_record_id=payload.school_record_id.strip(),
                is_active=True,
            )
            db.add(st)
            await db.flush()

    enrolment = Enrolment(
        school_id=principal.school_id,
        student_id=st.id,
        class_id=class_id,
        term=term,
        roll_number=payload.roll_number.strip(),
        status="ACTIVE",
    )
    db.add(enrolment)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(
            409,
            "ENROLMENT_CONFLICT",
            "Duplicate active roll_number or student enrolment in this class and term.",
        ) from exc

    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="ENROLMENT_CREATE",
        resource_type="enrolments",
        resource_id=enrolment.id,
        request_id=request_id,
        metadata={"class_id": str(class_id), "roll_number": enrolment.roll_number},
    )
    await db.commit()
    return EnrolmentResponse(
        id=enrolment.id,
        school_id=enrolment.school_id,
        student_id=enrolment.student_id,
        class_id=enrolment.class_id,
        term=enrolment.term,
        roll_number=enrolment.roll_number,
        status=enrolment.status,
        display_name=st.display_name,
        school_record_id=st.school_record_id,
        started_at=enrolment.started_at,
        ended_at=enrolment.ended_at,
        created_at=enrolment.created_at,
    )


@router.post("/classes/{class_id}/imports", response_model=RosterImportResponse)
async def import_class_roster(
    class_id: UUID,
    payload: RosterImportRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> RosterImportResponse:
    sc = await verify_class_access(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=class_id,
        allow_admin=False,
    )
    term = (payload.term or sc.term).strip()

    reader = csv.DictReader(io.StringIO(payload.csv_text.strip()))
    if not reader.fieldnames:
        raise AppError(422, "INVALID_CSV", "CSV header row is missing.")

    norm_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    required = {"roll_number", "display_name", "school_record_id"}
    if not required.issubset(norm_map.keys()):
        raise AppError(
            422,
            "INVALID_CSV",
            "CSV must contain headers: roll_number, display_name, school_record_id.",
        )

    existing_rolls = set(
        (
            await db.scalars(
                select(Enrolment.roll_number).where(
                    Enrolment.school_id == principal.school_id,
                    Enrolment.class_id == class_id,
                    Enrolment.term == term,
                    Enrolment.status == "ACTIVE",
                )
            )
        ).all()
    )
    existing_active_records = set(
        (
            await db.scalars(
                select(Student.school_record_id)
                .join(
                    Enrolment,
                    (Enrolment.school_id == Student.school_id)
                    & (Enrolment.student_id == Student.id),
                )
                .where(
                    Enrolment.school_id == principal.school_id,
                    Enrolment.class_id == class_id,
                    Enrolment.term == term,
                    Enrolment.status == "ACTIVE",
                )
            )
        ).all()
    )

    seen_rolls: set[str] = set()
    seen_records: set[str] = set()
    parsed_rows: list[RosterImportRowResult] = []
    valid_count = 0
    error_count = 0

    for idx, raw_row in enumerate(reader, start=1):
        roll = (raw_row.get(norm_map["roll_number"]) or "").strip()
        name = (raw_row.get(norm_map["display_name"]) or "").strip()
        rec_id = (raw_row.get(norm_map["school_record_id"]) or "").strip()
        err: str | None = None
        if not roll or not name or not rec_id:
            err = "Missing roll_number, display_name, or school_record_id."
        elif roll in seen_rolls or roll in existing_rolls:
            err = f"Duplicate active roll_number {roll!r}."
        elif rec_id in seen_records:
            err = f"Duplicate school_record_id {rec_id!r} in CSV."
        elif rec_id in existing_active_records:
            err = f"Student {rec_id!r} already has an active enrolment in this class and term."

        if err:
            error_count += 1
            parsed_rows.append(
                RosterImportRowResult(
                    row_number=idx,
                    school_record_id=rec_id,
                    display_name=name,
                    roll_number=roll,
                    action="ERROR",
                    error=err,
                )
            )
        else:
            seen_rolls.add(roll)
            seen_records.add(rec_id)
            valid_count += 1
            parsed_rows.append(
                RosterImportRowResult(
                    row_number=idx,
                    school_record_id=rec_id,
                    display_name=name,
                    roll_number=roll,
                    action="ENROL",
                )
            )

    if payload.mode == "preview":
        return RosterImportResponse(
            mode="preview",
            class_id=class_id,
            term=term,
            valid_count=valid_count,
            error_count=error_count,
            committed_count=0,
            rows=parsed_rows,
        )

    if error_count > 0:
        raise AppError(
            409,
            "ROSTER_IMPORT_CONFLICT",
            "CSV roster import contains duplicate rolls or validation errors.",
            details={"errors": [r.model_dump() for r in parsed_rows if r.error]},
        )

    committed = 0
    for row in parsed_rows:
        st = await db.scalar(
            select(Student).where(
                Student.school_id == principal.school_id,
                Student.school_record_id == row.school_record_id,
            )
        )
        if st is None:
            st = Student(
                school_id=principal.school_id,
                display_name=row.display_name,
                school_record_id=row.school_record_id,
                is_active=True,
            )
            db.add(st)
            await db.flush()
        enrol = Enrolment(
            school_id=principal.school_id,
            student_id=st.id,
            class_id=class_id,
            term=term,
            roll_number=row.roll_number,
            status="ACTIVE",
        )
        db.add(enrol)
        committed += 1

    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(
            409,
            "ROSTER_IMPORT_CONFLICT",
            "Duplicate active roll or student enrolment detected during import.",
        ) from exc

    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="ROSTER_IMPORT_COMMIT",
        resource_type="classes",
        resource_id=class_id,
        request_id=request_id,
        metadata={"term": term, "committed_count": committed},
    )
    await db.commit()
    return RosterImportResponse(
        mode="commit",
        class_id=class_id,
        term=term,
        valid_count=valid_count,
        error_count=0,
        committed_count=committed,
        rows=parsed_rows,
    )


@router.patch("/enrolments/{enrolment_id}", response_model=EnrolmentResponse)
async def patch_enrolment(
    enrolment_id: UUID,
    payload: EnrolmentPatchRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> EnrolmentResponse:
    enrol = await db.scalar(
        select(Enrolment).where(
            Enrolment.school_id == principal.school_id,
            Enrolment.id == enrolment_id,
        )
    )
    if enrol is None:
        raise AppError(404, "ENROLMENT_NOT_FOUND", "Enrolment not found.")

    await verify_class_access(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=enrol.class_id,
        allow_admin=False,
    )

    if payload.roll_number is not None:
        enrol.roll_number = payload.roll_number.strip()
    if payload.status is not None:
        enrol.status = payload.status
        if payload.status in {"WITHDRAWN", "ARCHIVED"}:
            enrol.ended_at = datetime.now(timezone.utc)
        else:
            enrol.ended_at = None

    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise AppError(409, "ENROLMENT_CONFLICT", "Roll number or student already active in class.") from exc

    st = await db.scalar(
        select(Student).where(Student.school_id == principal.school_id, Student.id == enrol.student_id)
    )
    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="ENROLMENT_PATCH",
        resource_type="enrolments",
        resource_id=enrol.id,
        request_id=request_id,
        metadata={"status": enrol.status, "roll_number": enrol.roll_number},
    )
    await db.commit()
    return EnrolmentResponse(
        id=enrol.id,
        school_id=enrol.school_id,
        student_id=enrol.student_id,
        class_id=enrol.class_id,
        term=enrol.term,
        roll_number=enrol.roll_number,
        status=enrol.status,
        display_name=st.display_name if st else None,
        school_record_id=st.school_record_id if st else None,
        started_at=enrol.started_at,
        ended_at=enrol.ended_at,
        created_at=enrol.created_at,
    )


async def _verify_student_access(
    db: AsyncSession,
    *,
    principal: Principal,
    student_id: UUID,
) -> Student:
    st = await db.scalar(
        select(Student).where(
            Student.school_id == principal.school_id,
            Student.id == student_id,
        )
    )
    if st is None:
        raise AppError(404, "STUDENT_NOT_FOUND", "Student not found.")

    match = await db.scalar(
        select(Enrolment.id)
        .join(
            TeacherClass,
            (TeacherClass.school_id == Enrolment.school_id)
            & (TeacherClass.class_id == Enrolment.class_id),
        )
        .where(
            Enrolment.school_id == principal.school_id,
            Enrolment.student_id == student_id,
            TeacherClass.teacher_id == principal.teacher_id,
        )
        .limit(1)
    )
    if match is None:
        raise AppError(403, "STUDENT_ACCESS_DENIED", "You are not assigned to this student's class.")
    return st


@router.get("/students/{student_id}/consents", response_model=list[ConsentResponse])
async def list_student_consents(
    student_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> list[ConsentResponse]:
    await _verify_student_access(db, principal=principal, student_id=student_id)
    rows = (
        await db.scalars(
            select(Consent)
            .where(Consent.school_id == principal.school_id, Consent.student_id == student_id)
            .order_by(Consent.created_at.desc())
        )
    ).all()
    return [
        ConsentResponse(
            id=c.id,
            school_id=c.school_id,
            student_id=c.student_id,
            purpose=c.purpose,
            policy_revision=c.policy_revision,
            recorded_by_teacher_id=c.recorded_by_teacher_id,
            evidence_ref=c.evidence_ref,
            granted_at=c.granted_at,
            expires_at=c.expires_at,
            withdrawn_at=c.withdrawn_at,
            created_at=c.created_at,
        )
        for c in rows
    ]


@router.post(
    "/students/{student_id}/consents",
    response_model=ConsentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_student_consent(
    student_id: UUID,
    payload: ConsentCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ConsentResponse:
    await _verify_student_access(db, principal=principal, student_id=student_id)
    consent = Consent(
        school_id=principal.school_id,
        student_id=student_id,
        purpose=payload.purpose,
        policy_revision=payload.policy_revision,
        recorded_by_teacher_id=principal.teacher_id,
        evidence_ref=payload.evidence_ref,
        expires_at=payload.expires_at,
    )
    db.add(consent)
    await db.flush()
    await write_audit_log(
        db,
        school_id=principal.school_id,
        actor_type="TEACHER",
        actor_id=principal.teacher_id,
        action="CONSENT_GRANTED",
        resource_type="consents",
        resource_id=consent.id,
        request_id=request_id,
        metadata={"purpose": payload.purpose.value, "student_id": str(student_id)},
    )
    await db.commit()
    return ConsentResponse(
        id=consent.id,
        school_id=consent.school_id,
        student_id=consent.student_id,
        purpose=consent.purpose,
        policy_revision=consent.policy_revision,
        recorded_by_teacher_id=consent.recorded_by_teacher_id,
        evidence_ref=consent.evidence_ref,
        granted_at=consent.granted_at,
        expires_at=consent.expires_at,
        withdrawn_at=consent.withdrawn_at,
        created_at=consent.created_at,
    )


@router.post("/consents/{consent_id}/withdraw", response_model=ConsentResponse)
async def withdraw_consent(
    consent_id: UUID,
    payload: ConsentWithdrawRequest | None = None,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ConsentResponse:
    consent = await db.scalar(
        select(Consent).where(Consent.school_id == principal.school_id, Consent.id == consent_id)
    )
    if consent is None:
        raise AppError(404, "CONSENT_NOT_FOUND", "Consent record not found.")

    await _verify_student_access(db, principal=principal, student_id=consent.student_id)
    if consent.withdrawn_at is None:
        consent.withdrawn_at = datetime.now(timezone.utc)
        await write_audit_log(
            db,
            school_id=principal.school_id,
            actor_type="TEACHER",
            actor_id=principal.teacher_id,
            action="CONSENT_WITHDRAWN",
            resource_type="consents",
            resource_id=consent.id,
            reason=payload.reason if payload else None,
            request_id=request_id,
        )
        await db.commit()

    return ConsentResponse(
        id=consent.id,
        school_id=consent.school_id,
        student_id=consent.student_id,
        purpose=consent.purpose,
        policy_revision=consent.policy_revision,
        recorded_by_teacher_id=consent.recorded_by_teacher_id,
        evidence_ref=consent.evidence_ref,
        granted_at=consent.granted_at,
        expires_at=consent.expires_at,
        withdrawn_at=consent.withdrawn_at,
        created_at=consent.created_at,
    )
