param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$AdminEmail = "admin@demo.school",
    [string]$AdminPassword = "",
    [string]$TeacherEmail = "teacher@demo.school",
    [string]$TeacherPassword = "",
    [string]$WorkerToken = ""
)

$ErrorActionPreference = "Stop"

# Read fallback defaults from .env only if not explicitly passed (never echo secret values)
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$envFile = Join-Path $repoRoot ".env"
$envMap = @{}
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $envMap[$parts[0].Trim()] = $parts[1].Trim()
        }
    }
}

if (-not $AdminPassword) {
    $AdminPassword = if ($env:SEED_ADMIN_PASSWORD) { $env:SEED_ADMIN_PASSWORD } elseif ($envMap.ContainsKey("SEED_ADMIN_PASSWORD")) { $envMap["SEED_ADMIN_PASSWORD"] } else { "AdminDemo!2026" }
}
if (-not $TeacherPassword) {
    $TeacherPassword = if ($env:SEED_TEACHER_PASSWORD) { $env:SEED_TEACHER_PASSWORD } elseif ($envMap.ContainsKey("SEED_TEACHER_PASSWORD")) { $envMap["SEED_TEACHER_PASSWORD"] } else { "TeacherDemo!2026" }
}
if (-not $WorkerToken) {
    $WorkerToken = if ($env:WORKER_TOKEN) { $env:WORKER_TOKEN } elseif ($envMap.ContainsKey("WORKER_TOKEN")) { $envMap["WORKER_TOKEN"] } else { "dev-worker-token-local" }
}

$scratchDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ml_lite_e2e_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $scratchDir -Force | Out-Null

function Invoke-CurlJson {
    param(
        [string]$Method,
        [string]$Url,
        [string]$Token = "",
        [string]$Body = "",
        [hashtable]$ExtraHeaders = @{},
        [int[]]$ExpectedStatus = @(200)
    )
    $respFile = Join-Path $scratchDir ("resp_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8) + ".txt")
    $hdrFile = Join-Path $scratchDir ("hdr_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8) + ".txt")
    $args = @("-sS", "-D", $hdrFile, "-o", $respFile, "-w", "%{http_code}", "-X", $Method)
    if ($Token) {
        $args += @("-H", "Authorization: Bearer $Token")
    }
    foreach ($k in $ExtraHeaders.Keys) {
        $args += @("-H", "${k}: $($ExtraHeaders[$k])")
    }
    if ($Body -ne "") {
        $bodyFile = Join-Path $scratchDir ("body_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8) + ".json")
        [System.IO.File]::WriteAllText($bodyFile, $Body, [System.Text.UTF8Encoding]::new($false))
        $args += @("-H", "Content-Type: application/json", "--data-binary", "@$bodyFile")
    }
    $args += $Url
    $statusStr = & curl.exe @args
    if ($LASTEXITCODE -ne 0) {
        throw "curl.exe failed ($LASTEXITCODE) for $Method $Url"
    }
    $status = [int]$statusStr.Trim()
    $rawBody = if (Test-Path $respFile) { [System.IO.File]::ReadAllText($respFile, [System.Text.UTF8Encoding]::new($false)) } else { "" }
    $rawHeaders = if (Test-Path $hdrFile) { [System.IO.File]::ReadAllText($hdrFile) } else { "" }

    if ($ExpectedStatus -notcontains $status) {
        throw "Unexpected HTTP $status for $Method $Url (expected $($ExpectedStatus -join '/')). Body: $rawBody"
    }
    $parsed = $null
    if ($rawBody.Trim().StartsWith("{") -or $rawBody.Trim().StartsWith("[")) {
        $parsed = $rawBody | ConvertFrom-Json
    }
    $etagMatch = [regex]::Match($rawHeaders, "(?im)^ETag:\s*(.+)$")
    $etagVal = if ($etagMatch.Success) { $etagMatch.Groups[1].Value.Trim() } else { "" }
    return [PSCustomObject]@{
        Status = $status
        Raw = $rawBody
        Headers = $rawHeaders
        ETag = $etagVal
        Json = $parsed
    }
}

function Invoke-CurlUploadFile {
    param(
        [string]$UploadUrl,
        [string]$FilePath,
        [string]$ContentType
    )
    $fullUrl = if ($UploadUrl.StartsWith("http")) { $UploadUrl } else { "$BaseUrl$UploadUrl" }
    $statusStr = & curl.exe -sS -o NUL -w "%{http_code}" -X PUT -H "Content-Type: $ContentType" --data-binary "@$FilePath" $fullUrl
    if ($LASTEXITCODE -ne 0) { throw "curl PUT failed for $fullUrl" }
    $status = [int]$statusStr.Trim()
    if ($status -ne 200) { throw "Expected HTTP 200 from storage PUT $fullUrl, got $status" }
}

function Invoke-CurlDownload {
    param(
        [string]$Url,
        [string]$Token = "",
        [string]$OutFile,
        [int[]]$ExpectedStatus = @(200)
    )
    $hdrFile = Join-Path $scratchDir ("dlhdr_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8) + ".txt")
    $args = @("-sS", "-D", $hdrFile, "-o", $OutFile, "-w", "%{http_code}", "-X", "GET")
    if ($Token) { $args += @("-H", "Authorization: Bearer $Token") }
    $fullUrl = if ($Url.StartsWith("http")) { $Url } else { "$BaseUrl$Url" }
    $args += $fullUrl
    $statusStr = & curl.exe @args
    if ($LASTEXITCODE -ne 0) { throw "curl GET download failed for $fullUrl" }
    $status = [int]$statusStr.Trim()
    if ($ExpectedStatus -notcontains $status) { throw "Unexpected HTTP $status downloading $fullUrl" }
    return [System.IO.File]::ReadAllText($hdrFile)
}

function Run-WorkerDrain {
    param([int]$MaxRounds = 10)
    $pyCode = @"
import os, sys
from shared.schemas import TaskKind
from worker.worker_kaggle import KaggleWorkerRunner

runner = KaggleWorkerRunner(
    backend_url=sys.argv[1],
    worker_id='e2e-local-cpu-worker',
    worker_token=sys.argv[2],
    skills=list(TaskKind),
    use_gpu=False,
)
count = 0
try:
    for _ in range(int(sys.argv[3])):
        if not runner.run_once():
            break
        count += 1
finally:
    runner.close()
print(count)
"@
    $pyFile = Join-Path $scratchDir "drain_worker.py"
    [System.IO.File]::WriteAllText($pyFile, $pyCode, [System.Text.UTF8Encoding]::new($false))
    $oldPP = $env:PYTHONPATH
    $env:PYTHONPATH = "$repoRoot"
    try {
        $out = & python $pyFile $BaseUrl $WorkerToken $MaxRounds
        if ($LASTEXITCODE -ne 0) { throw "Worker drain failed" }
        return [int](@($out)[-1].ToString().Trim())
    } finally {
        $env:PYTHONPATH = $oldPP
    }
}

try {
    Write-Host "=== 1. Health & Authentication Flow (curl.exe) ==="
    $health = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/health"
    if ($health.Json.status -ne "ok" -or -not $health.Json.schema_ready) {
        throw "Health check failed: $($health.Raw)"
    }
    Write-Host "Health OK: cloud_ai_enabled=$($health.Json.cloud_ai_enabled), flags=$($health.Json.flags | ConvertTo-Json -Compress)"

    $adminLogin = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/login" -Body (@{ email = $AdminEmail; password = $AdminPassword } | ConvertTo-Json -Compress)
    $adminTok = $adminLogin.Json.access_token

    $teacherLogin = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/login" -Body (@{ email = $TeacherEmail; password = $TeacherPassword } | ConvertTo-Json -Compress)
    $teacherTok = $teacherLogin.Json.access_token
    $teacherRefresh = $teacherLogin.Json.refresh_token

    $refreshed = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/refresh" -Body (@{ refresh_token = $teacherRefresh } | ConvertTo-Json -Compress)
    $teacherTok2 = $refreshed.Json.access_token
    $teacherRefresh2 = $refreshed.Json.refresh_token
    # Reuse old refresh token -> 401
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/refresh" -Body (@{ refresh_token = $teacherRefresh } | ConvertTo-Json -Compress) -ExpectedStatus @(401)
    # Re-login fresh teacher session after family revocation
    $teacherLogin = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/login" -Body (@{ email = $TeacherEmail; password = $TeacherPassword } | ConvertTo-Json -Compress)
    $teacherTok = $teacherLogin.Json.access_token

    # Test logout revokes token
    $tmpLogout = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/login" -Body (@{ email = $TeacherEmail; password = $TeacherPassword } | ConvertTo-Json -Compress)
    $tmpTok = $tmpLogout.Json.access_token
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/logout" -Token $tmpTok -Body "{}" -ExpectedStatus @(204)
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/me" -Token $tmpTok -ExpectedStatus @(401)

    $me = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/me" -Token $teacherTok
    $classId = $me.Json.classes[0].class_id
    $subjectId = $me.Json.classes[0].subject_id
    Write-Host "Authenticated Teacher OK (class=$classId, subject=$subjectId)"

    Write-Host "=== 2. Admin, RBAC, Roster, Classes, Subjects, Enrolments & Consents ==="
    $suffix = [System.Guid]::NewGuid().ToString("N").Substring(0, 6)
    $tbEmail = "teacher_b_${suffix}@demo.school"
    $tbCreate = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/admin/teachers" -Token $adminTok -Body (@{
        email = $tbEmail; password = "TeacherB!2026"; full_name = "E2E Teacher B"; role = "TEACHER"; reason = "E2E RBAC check"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $tbId = $tbCreate.Json.id
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/admin/teachers/$tbId" -Token $adminTok -Body (@{
        full_name = "E2E Teacher B Updated"; is_active = $true; reason = "Update display name"
    } | ConvertTo-Json -Compress)

    $newCls = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/classes" -Token $adminTok -Body (@{
        name = "Class E2E-$suffix"; division = "A"; term = "2026-T1"; academic_year = "2026"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $newClsId = $newCls.Json.id
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/classes" -Token $adminTok
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/subjects" -Token $teacherTok
    $newSubj = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/subjects" -Token $adminTok -Body (@{
        code = "E2E$suffix"; name = "E2E Subject $suffix"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $null = Invoke-CurlJson -Method "PUT" -Url "$BaseUrl/v1/classes/$newClsId/teachers" -Token $adminTok -Body (@{
        assignments = @(@{ teacher_id = $tbId; subject_id = $subjectId }); reason = "Isolate Teacher B to Class E2E"
    } | ConvertTo-Json -Compress -Depth 4)

    $tbLogin = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/auth/login" -Body (@{ email = $tbEmail; password = "TeacherB!2026" } | ConvertTo-Json -Compress)
    $tbTok = $tbLogin.Json.access_token
    # T01 cross-teacher isolation -> 403
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/classes/$classId/students" -Token $tbTok -ExpectedStatus @(403)

    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/classes?term=2026-T1" -Token $teacherTok
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/subjects?class_id=$classId&term=2026-T1" -Token $teacherTok
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/students?class_id=$classId&term=2026-T1" -Token $teacherTok
    $stSolo = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/students" -Token $teacherTok -Body (@{
        display_name = "Solo E2E"; school_record_id = "SOLO-$suffix"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $enrolResp = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/classes/$classId/students" -Token $teacherTok -Body (@{
        student_id = $stSolo.Json.id; roll_number = "E2E-$suffix"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $enrolId = $enrolResp.Json.id
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/enrolments/$enrolId" -Token $teacherTok -Body (@{
        status = "WITHDRAWN"
    } | ConvertTo-Json -Compress)

    $csvPreview = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/classes/$classId/imports" -Token $teacherTok -Body (@{
        mode = "preview"; csv_text = "roll_number,display_name,school_record_id`n201,Import Student,IMP-$suffix`n998,Dup Active,DEMO-101"
    } | ConvertTo-Json -Compress)
    if ($csvPreview.Json.valid_count -ne 1 -or $csvPreview.Json.error_count -ne 1) { throw "CSV preview active-student conflict check failed" }

    $classStudents = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/classes/$classId/students" -Token $teacherTok
    $student101Id = $classStudents.Json.items[0].student_id
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/admin/audit?limit=5" -Token $adminTok

    Write-Host "=== 3. Media Two-Stage Presign, Confirm, Spoof Rejection, PDF Worker & Delete ==="
    # Generate local PNG + PDF + synthetic template PNG + 186-grid PNG via Python
    $genPy = @"
import io, json, sys
from pathlib import Path
import cv2
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from worker.grid_slicer import generate_synthetic_186_grid_sheet

out_dir = Path(sys.argv[1])
img = Image.new('RGB', (400, 160), (255, 255, 255))
img.save(out_dir / 'sample_page.png', format='PNG')
(out_dir / 'spoof.png').write_bytes(b'%PDF-1.4 spoofed')

writer = PdfWriter()
page = writer.add_blank_page(width=612, height=792)
ops = ['BT', '/F1 12 Tf', '1 0 0 1 60 740 Tm (Q1 Explain binary search complexity in sorted arrays.) Tj', 'ET']
stream = DecodedStreamObject()
stream.set_data('\n'.join(ops).encode('latin-1'))
page[NameObject('/Contents')] = writer._add_object(stream)
page[NameObject('/Resources')] = DictionaryObject({
    NameObject('/Font'): DictionaryObject({
        NameObject('/F1'): DictionaryObject({
            NameObject('/Type'): NameObject('/Font'),
            NameObject('/Subtype'): NameObject('/Type1'),
            NameObject('/BaseFont'): NameObject('/Helvetica'),
        })
    })
})
with open(out_dir / 'qbank.pdf', 'wb') as fh:
    writer.write(fh)

grid_bgr = generate_synthetic_186_grid_sheet(perspective_shift=(0.01, 0.01))
cv2.imwrite(str(out_dir / 'grid186.png'), grid_bgr)
"@
    $genPyFile = Join-Path $scratchDir "gen_fixtures.py"
    [System.IO.File]::WriteAllText($genPyFile, $genPy, [System.Text.UTF8Encoding]::new($false))
    $oldPP = $env:PYTHONPATH
    $env:PYTHONPATH = "$repoRoot"
    try {
        & python $genPyFile $scratchDir
        if ($LASTEXITCODE -ne 0) { throw "Fixture generation failed" }
    } finally {
        $env:PYTHONPATH = $oldPP
    }

    # Spoofed PNG check -> 422
    $spoofLen = (Get-Item (Join-Path $scratchDir "spoof.png")).Length
    $pSpoof = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "SUBMISSION_PAGE"; mime_type = "image/png"; size_bytes = $spoofLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pSpoof.Json.upload_url -FilePath (Join-Path $scratchDir "spoof.png") -ContentType "image/png"
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pSpoof.Json.media_id)/confirm" -Token $teacherTok -ExpectedStatus @(422)

    # Valid PNG + Delete check
    $pngPath = Join-Path $scratchDir "sample_page.png"
    $pngLen = (Get-Item $pngPath).Length
    $pDel = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "SUBMISSION_PAGE"; mime_type = "image/png"; size_bytes = $pngLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pDel.Json.upload_url -FilePath $pngPath -ContentType "image/png"
    $cDel = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pDel.Json.media_id)/confirm" -Token $teacherTok
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/uploads/$($pDel.Json.media_id)" -Token $teacherTok
    $accDel = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/media/$($pDel.Json.media_id)/access" -Token $teacherTok
    $dlTmp = Join-Path $scratchDir "dl_png.png"
    $null = Invoke-CurlDownload -Url $accDel.Json.access_url -OutFile $dlTmp
    $null = Invoke-CurlJson -Method "DELETE" -Url "$BaseUrl/v1/media/$($pDel.Json.media_id)" -Token $teacherTok

    # PDF upload -> 202 VERIFYING -> worker VERIFY_MEDIA -> READY
    $pdfPath = Join-Path $scratchDir "qbank.pdf"
    $pdfLen = (Get-Item $pdfPath).Length
    $pPdf = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "QUESTION_BANK_FILE"; mime_type = "application/pdf"; size_bytes = $pdfLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pPdf.Json.upload_url -FilePath $pdfPath -ContentType "application/pdf"
    $cPdf = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pPdf.Json.media_id)/confirm" -Token $teacherTok -ExpectedStatus @(202)
    $ranPdf = Run-WorkerDrain -MaxRounds 3
    if ($ranPdf -lt 1) { throw "Expected worker to process VERIFY_MEDIA" }
    $pdfStatus = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/uploads/$($pPdf.Json.media_id)" -Token $teacherTok
    if ($pdfStatus.Json.lifecycle_state -ne "READY") { throw "PDF did not become READY" }
    Write-Host "Media two-stage upload + PDF worker verify OK"

    Write-Host "=== 4. Exams, Questions, Keys, Publish & Corner-Marked Print PDFs ==="
    $examCreate = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams" -Token $teacherTok -Body (@{
        class_id = $classId; subject_id = $subjectId; title = "E2E Corner Exam $suffix"; capture_mode = "TEMPLATE_FIRST"; total_marks = "4.0"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $examId = $examCreate.Json.id
    $examEtag = $examCreate.Json.etag
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams" -Token $teacherTok
    $examPatch = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/exams/$examId" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$examEtag`"" } -Body (@{
        title = "E2E Corner Exam Updated $suffix"
    } | ConvertTo-Json -Compress)
    $examEtag = $examPatch.Json.etag
    # Stale If-Match -> 412
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/exams/$examId" -Token $teacherTok -ExtraHeaders @{ "If-Match" = '"999"' } -Body '{"title":"Stale"}' -ExpectedStatus @(412)

    $qAdd = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$examId/questions" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$examEtag`"" } -Body (@{
        label = "Q1"; prompt_text = "Explain osmosis."; max_marks = "4.0"; mark_step = "0.5"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $qId = $qAdd.Json.source_question_id
    $qPatch = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/questions/$qId" -Token $teacherTok -Body (@{
        prompt_text = "Explain osmosis in plant cells."
    } | ConvertTo-Json -Compress)
    $keyPut = Invoke-CurlJson -Method "PUT" -Url "$BaseUrl/v1/questions/$qId/answer-key" -Token $teacherTok -Body (@{
        source = "TEACHER_TYPED"
        reference_text = "Water moves across a semipermeable membrane from high water potential to low water potential."
        criteria = @(
            @{ id = "c1"; description = "Semipermeable membrane"; max_marks = "2.0"; alternatives = @() },
            @{ id = "c2"; description = "Water potential gradient"; max_marks = "2.0"; alternatives = @() }
        )
    } | ConvertTo-Json -Compress -Depth 5) -ExpectedStatus @(201)
    $akId = $keyPut.Json.id
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/answer-keys/$akId/approve" -Token $teacherTok

    $examPub = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$examId/publish" -Token $teacherTok -Body "{}"
    $examDetail = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams/$examId" -Token $teacherTok
    if ($examDetail.Json.state -ne "PUBLISHED") { throw "Exam did not publish" }

    $studentPdfOut = Join-Path $scratchDir "student_paper.pdf"
    $teacherPdfOut = Join-Path $scratchDir "teacher_key.pdf"
    $null = Invoke-CurlDownload -Url "$BaseUrl/v1/exams/$examId/print?variant=student&format=pdf" -Token $teacherTok -OutFile $studentPdfOut
    $null = Invoke-CurlDownload -Url "$BaseUrl/v1/exams/$examId/print?variant=teacher_key&format=pdf" -Token $teacherTok -OutFile $teacherPdfOut
    $printJson = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams/$examId/print?variant=student&format=json" -Token $teacherTok
    Write-Host "Exam published & corner-marked PDFs verified (pages=$($printJson.Json.template_layout.page_count))"

    # Render synthetic corner-marked answer sheet matching template boxes
    $tplPy = @"
import json, sys
from pathlib import Path
import cv2
from worker.pdf_and_template import generate_synthetic_fiducial_sheet

layout = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
boxes = [b for b in layout['template_layout']['boxes'] if b['page_number'] == 1]
bgr = generate_synthetic_fiducial_sheet(width=800, height=1130, boxes=boxes, perspective_shift=(0.01, 0.01))
cv2.imwrite(sys.argv[2], bgr)
"@
    $tplJsonPath = Join-Path $scratchDir "print_layout.json"
    [System.IO.File]::WriteAllText($tplJsonPath, $printJson.Raw, [System.Text.UTF8Encoding]::new($false))
    $tplPngPath = Join-Path $scratchDir "student_sheet_1.png"
    $tplPyFile = Join-Path $scratchDir "gen_tpl_sheet.py"
    [System.IO.File]::WriteAllText($tplPyFile, $tplPy, [System.Text.UTF8Encoding]::new($false))
    $oldPP = $env:PYTHONPATH
    $env:PYTHONPATH = "$repoRoot"
    try {
        & python $tplPyFile $tplJsonPath $tplPngPath
        if ($LASTEXITCODE -ne 0) { throw "Synthetic template sheet generation failed" }
    } finally {
        $env:PYTHONPATH = $oldPP
    }

    Write-Host "=== 5. Submissions, Worker Claim/Heartbeat/Urls/Fail/Retry, Live Groq Grading & Release/CSV ==="
    $rosterResp = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams/$examId/roster" -Token $teacherTok
    $rosterJson = @($rosterResp.Json)
    if ($rosterJson.Count -lt 3) { throw "Expected 3 frozen roster entries, got $($rosterJson.Count)" }
    $r101Id = $rosterJson[0].id
    $r102Id = $rosterJson[1].id
    $r103Id = $rosterJson[2].id

    $subCreate = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$examId/submissions" -Token $teacherTok -ExtraHeaders @{ "Idempotency-Key" = "e2e-sub-$suffix" } -Body (@{ exam_roster_id = $r101Id } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $subId = $subCreate.Json.id
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams/$examId/submissions" -Token $teacherTok

    # Upload corner-marked page
    $tplLen = (Get-Item $tplPngPath).Length
    $pPage = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "SUBMISSION_PAGE"; mime_type = "image/png"; size_bytes = $tplLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pPage.Json.upload_url -FilePath $tplPngPath -ContentType "image/png"
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pPage.Json.media_id)/confirm" -Token $teacherTok
    $pagesAttached = Invoke-CurlJson -Method "PUT" -Url "$BaseUrl/v1/submissions/$subId/pages" -Token $teacherTok -Body (@{ media_ids = @($pPage.Json.media_id) } | ConvertTo-Json -Compress)
    $pageId = $pagesAttached.Json[0].id

    $procResp = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/submissions/$subId/process" -Token $teacherTok -Body "{}" -ExpectedStatus @(202)
    $mapJobId = $procResp.Json.job_ids[0]
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/jobs/$mapJobId" -Token $teacherTok
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/ai/status" -Token $teacherTok

    # Drain worker: executes MAP_SUBMISSION_PAGES + OCR_HANDWRITING
    $ranSub = Run-WorkerDrain -MaxRounds 5
    if ($ranSub -lt 2) { throw "Expected MAP_SUBMISSION_PAGES + OCR_HANDWRITING to run, ran=$ranSub" }

    $subDetail = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/submissions/$subId" -Token $teacherTok
    $ansId = $subDetail.Json.answers[0].id
    $ansEtag = $subDetail.Json.answers[0].etag

    # Patch spans + patch text
    $spResp = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/answers/$ansId/spans" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$ansEtag`"" } -Body (@{
        mapping_status = "MAPPED"
        spans = @(@{ page_id = $pageId; span_order = 1; norm_bbox = @{ x = 0.1; y = 0.2; w = 0.8; h = 0.25 }; source = "TEACHER_MANUAL"; is_confirmed = $true })
    } | ConvertTo-Json -Compress -Depth 5)
    $ansEtag = $spResp.Json.etag

    $txtResp = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/answers/$ansId/text" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$ansEtag`"" } -Body (@{
        transcript_text = "Osmosis is movement of water across a semipermeable membrane from high water potential to low water potential."
        edit_reason = "Verified OCR transcript"
    } | ConvertTo-Json -Compress)
    $ansEtag = $txtResp.Json.etag

    # Live Groq grading call (falls back cleanly to queued_worker if Groq unavailable/rate-limited)
    $gradeLive = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/answers/$ansId/grade" -Token $teacherTok -Body '{"force_worker":false}' -ExpectedStatus @(200, 202)
    Write-Host "Live Groq grade mode=$($gradeLive.Json.mode) status=$($gradeLive.Status)"
    if ($gradeLive.Status -eq 200) {
        Write-Host "Groq draft validation_status=$($gradeLive.Json.draft.validation_status), raw_total=$($gradeLive.Json.draft.raw_total)"
        if ($gradeLive.Json.draft.validation_status -ne "VALID") { throw "Expected VALID Groq grading draft" }
    }
    # Force worker fallback + test worker heartbeat/urls/fail/retry + manual takeover
    $gradeWorker = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/answers/$ansId/grade" -Token $teacherTok -Body '{"force_worker":true}' -ExpectedStatus @(202)
    $wJobId = $gradeWorker.Json.job_id

    # Exercise worker claim, heartbeat, urls, fail, and teacher retry via curl.exe
    $claimResp = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/worker/jobs/claim" -Token $WorkerToken -Body (@{
        worker_id = "curl-test-worker"; skills = @("GRADE_ANSWER"); max_jobs = 1
    } | ConvertTo-Json -Compress)
    $leaseTok = $claimResp.Json.lease_token
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/worker/jobs/$wJobId/heartbeat" -Token $WorkerToken -Body (@{
        worker_id = "curl-test-worker"; lease_token = $leaseTok
    } | ConvertTo-Json -Compress)
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/worker/jobs/$wJobId/urls" -Token $WorkerToken -Body (@{
        worker_id = "curl-test-worker"; lease_token = $leaseTok; media_ids = @($pPage.Json.media_id)
    } | ConvertTo-Json -Compress)
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/worker/jobs/$wJobId/fail" -Token $WorkerToken -Body (@{
        worker_id = "curl-test-worker"; lease_token = $leaseTok; error_code = "TEST_ABORT"; error_message = "Simulated failure"; retryable = $false
    } | ConvertTo-Json -Compress)
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/jobs/$wJobId/retry" -Token $teacherTok -Body '{"reason":"Retry after worker recovery"}' -ExpectedStatus @(202)

    # Manual takeover cancels active job
    $manTakeover = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/submissions/$subId/manual" -Token $teacherTok -Body '{"reason":"Teacher manual grading"}'
    $subDetail2 = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/submissions/$subId" -Token $teacherTok
    $ansNow = $subDetail2.Json.answers[0]

    $null = Invoke-CurlJson -Method "PUT" -Url "$BaseUrl/v1/answers/$ansId/decision" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$($ansNow.etag)`"" } -Body (@{
        criterion_marks = @(
            @{ id = "c1"; marks = "2.0"; evidence = "semipermeable membrane" },
            @{ id = "c2"; marks = "1.5"; evidence = "high water potential to low water potential" }
        )
        is_counted = $true
        override_reason = "Teacher verified final marks"
    } | ConvertTo-Json -Compress -Depth 5)

    $app1 = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/submissions/$subId/approve" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$($subDetail2.Json.etag)`"" } -Body "{}"
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/exam-roster/$r102Id" -Token $teacherTok -Body '{"attendance_status":"ABSENT"}'
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/exam-roster/$r103Id" -Token $teacherTok -Body '{"attendance_status":"EXCLUDED","exclusion_reason":"Exempt"}'

    $rel1 = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$examId/results/publish" -Token $teacherTok -Body "{}" -ExpectedStatus @(201)
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/exams/$examId/results" -Token $teacherTok
    $csv1Out = Join-Path $scratchDir "results_r1.csv"
    $null = Invoke-CurlDownload -Url "$BaseUrl/v1/exams/$examId/results.csv" -Token $teacherTok -OutFile $csv1Out

    # Reopen -> revision 2 -> update marks -> publish rev 2
    $reopen = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/submissions/$subId/reopen" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$($app1.Json.etag)`"" } -Body '{"reason":"Recheck partial credit"}' -ExpectedStatus @(201)
    $sub2Id = $reopen.Json.id
    $sub2Det = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/submissions/$sub2Id" -Token $teacherTok
    $ans2 = $sub2Det.Json.answers[0]
    $null = Invoke-CurlJson -Method "PUT" -Url "$BaseUrl/v1/answers/$($ans2.id)/decision" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$($ans2.etag)`"" } -Body (@{
        criterion_marks = @(
            @{ id = "c1"; marks = "2.0"; evidence = "semipermeable membrane" },
            @{ id = "c2"; marks = "2.0"; evidence = "high water potential to low water potential" }
        )
        is_counted = $true
        override_reason = "Awarded full marks on recheck"
    } | ConvertTo-Json -Compress -Depth 5)
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/submissions/$sub2Id/approve" -Token $teacherTok -ExtraHeaders @{ "If-Match" = "`"$($sub2Det.Json.etag)`"" } -Body "{}"
    $rel2 = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$examId/results/publish" -Token $teacherTok -Body "{}" -ExpectedStatus @(201)
    if ($rel2.Json.release_revision -ne 2) { throw "Expected release_revision 2" }

    Write-Host "=== 6. M6 Question Banks & AI Key Drafts ==="
    $bank = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/question-banks" -Token $teacherTok -Body (@{
        subject_id = $subjectId; title = "E2E Bank $suffix"; media_ids = @($pPdf.Json.media_id)
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $bankId = $bank.Json.id
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/question-banks/$bankId/analyze" -Token $teacherTok -Body '{"use_cloud_ai":true}' -ExpectedStatus @(202)
    $ranBank = Run-WorkerDrain -MaxRounds 5
    if ($ranBank -lt 1) { throw "Expected bank extraction worker job to run" }
    $bankDet = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/question-banks/$bankId" -Token $teacherTok
    if ($bankDet.Json.status -ne "REVIEW" -or $bankDet.Json.questions.Count -lt 1) {
        throw "Question bank did not reach REVIEW with questions: $($bankDet.Raw)"
    }
    $savedBank = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/question-banks/$bankId/save" -Token $teacherTok -Body '{"approve_all":true}'
    $qvId = $savedBank.Json.questions[0].question_version_id
    $qBankQId = $savedBank.Json.questions[0].question_id

    $draftExam = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams" -Token $teacherTok -Body (@{
        class_id = $classId; subject_id = $subjectId; title = "Bank Import Exam $suffix"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/exams/$($draftExam.Json.id)/import-questions" -Token $teacherTok -Body (@{
        question_version_ids = @($qvId)
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)

    $genKey = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/questions/$qBankQId/generate-key" -Token $teacherTok -Body '{"use_cloud_ai":true}' -ExpectedStatus @(201, 202)
    Write-Host "M6 generate-key status=$($genKey.Status) mode=$($genKey.Json.status)"

    Write-Host "=== 7. M7 Handwriting Profiles, 186-Grid, Writing Sample & Consent-Gated Export ==="
    $gridPdfOut = Join-Path $scratchDir "grid186.pdf"
    $gridHdr = Invoke-CurlDownload -Url "$BaseUrl/v1/students/$student101Id/grid-template?format=pdf" -Token $teacherTok -OutFile $gridPdfOut
    $sheetCode = [regex]::Match($gridHdr, "(?im)^X-Sheet-Code:\s*(.+)$").Groups[1].Value.Trim()
    $csId = [regex]::Match($gridHdr, "(?im)^X-Capture-Sheet-Id:\s*(.+)$").Groups[1].Value.Trim()

    $gridPngPath = Join-Path $scratchDir "grid186.png"
    $gridLen = (Get-Item $gridPngPath).Length
    $pGrid = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "CAPTURE_SHEET"; mime_type = "image/png"; size_bytes = $gridLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pGrid.Json.upload_url -FilePath $gridPngPath -ContentType "image/png"
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pGrid.Json.media_id)/confirm" -Token $teacherTok

    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/students/$student101Id/capture-sheets" -Token $teacherTok -Body (@{
        sheet_code = $sheetCode; media_id = $pGrid.Json.media_id
    } | ConvertTo-Json -Compress) -ExpectedStatus @(202)
    $ranGrid = Run-WorkerDrain -MaxRounds 3
    if ($ranGrid -lt 1) { throw "Expected SLICE_CAPTURE_GRID to run" }

    # Duplicate sample -> 409; find a sample ID and PATCH relabel + accept
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/students/$student101Id/samples" -Token $teacherTok -Body (@{
        capture_sheet_id = $csId; char_label = "Z"; char_category = "UPPER"; sample_index = 1
    } | ConvertTo-Json -Compress) -ExpectedStatus @(409)

    $samplesResp = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/students/$student101Id/samples?capture_sheet_id=$csId" -Token $teacherTok
    $sample5 = @($samplesResp.Json) | Where-Object { $_.char_label -eq "5" -and $_.sample_index -eq 3 } | Select-Object -First 1
    if (-not $sample5) { throw "Could not locate DIGIT_5_3 sample via API" }
    $sample5Id = $sample5.id
    $relabel = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/samples/$sample5Id" -Token $teacherTok -Body '{"char_label":"s","is_accepted":true}'
    if ($relabel.Json.char_label -ne "s" -or $relabel.Json.char_category -ne "LOWER") { throw "Sample relabel failed" }

    # Writing sample -> worker OCR -> teacher verify -> profile
    $pWs = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/presign" -Token $teacherTok -Body (@{
        purpose = "WRITING_SAMPLE"; mime_type = "image/png"; size_bytes = $pngLen
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    Invoke-CurlUploadFile -UploadUrl $pWs.Json.upload_url -FilePath $pngPath -ContentType "image/png"
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/uploads/$($pWs.Json.media_id)/confirm" -Token $teacherTok
    $wsCreate = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/students/$student101Id/writing-samples" -Token $teacherTok -Body (@{
        prompt_text = "Copy the calibration paragraph."; media_id = $pWs.Json.media_id
    } | ConvertTo-Json -Compress) -ExpectedStatus @(202)
    $null = Run-WorkerDrain -MaxRounds 3
    $null = Invoke-CurlJson -Method "PATCH" -Url "$BaseUrl/v1/writing-samples/$($wsCreate.Json.id)" -Token $teacherTok -Body '{"verified_text":"The model cat sat on the mat."}'
    $prof = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/students/$student101Id/profile" -Token $teacherTok
    if ($prof.Json.character_sample_count -lt 186) { throw "Expected 186 character samples in profile" }
    Write-Host "M7 profile summary: $($prof.Json.writing_style_summary)"

    # Consent-gated Research Export
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/research/exports" -Token $teacherTok -Body (@{
        student_ids = @($student101Id); dataset_version = "e2e-v1"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(403)
    $consent = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/students/$student101Id/consents" -Token $teacherTok -Body '{"purpose":"RESEARCH_EXPORT","policy_revision":"2026.1","evidence_ref":"e2e-form"}' -ExpectedStatus @(201)
    $null = Invoke-CurlJson -Method "GET" -Url "$BaseUrl/v1/students/$student101Id/consents" -Token $teacherTok
    $expOk = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/research/exports" -Token $teacherTok -Body (@{
        student_ids = @($student101Id); dataset_version = "e2e-v1"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(201)
    $expJsonOut = Join-Path $scratchDir "export_bundle.json"
    $null = Invoke-CurlDownload -Url $expOk.Json.download_url -OutFile $expJsonOut
    $expRaw = [System.IO.File]::ReadAllText($expJsonOut)
    if ($expRaw.Contains("Student 101") -or $expRaw.Contains("DEMO-101")) { throw "PII leaked in research export!" }
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/consents/$($consent.Json.id)/withdraw" -Token $teacherTok -Body '{"reason":"E2E test complete"}'
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/research/exports" -Token $teacherTok -Body (@{
        student_ids = @($student101Id); dataset_version = "e2e-v2"
    } | ConvertTo-Json -Compress) -ExpectedStatus @(403)

    Write-Host "=== 8. Admin Retention Purge ==="
    $null = Invoke-CurlJson -Method "POST" -Url "$BaseUrl/v1/admin/retention/purge" -Token $adminTok -Body '{"reason":"E2E purge check"}'

    Write-Host "ALL LIVE E2E CURL CHECKS PASSED!"
} finally {
    if (Test-Path $scratchDir) {
        Remove-Item -Recurse -Force $scratchDir -ErrorAction SilentlyContinue
    }
}
