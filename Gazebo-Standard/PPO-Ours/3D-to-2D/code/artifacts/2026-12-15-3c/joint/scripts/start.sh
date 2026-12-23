set -eu
cd "$T"
trap 'echo failed > "$JOB/status"' ERR
echo tests > "$JOB/status"
"$VEP" "$JOB/validate.py"
"$VEP" -m unittest test_stage3c test_stage2a test_rear_tracking test_course_geometry
echo training > "$JOB/status"
"$VEP" -u run_course.py train --stage 3C-rgb --model "$BASE3B" --output "$JOB/train" --updates 30 --seed 17 --joint-curriculum
echo trained > "$JOB/status"
