# Pass a plain-SQL pg_dump through, but stop at any psql meta-command
# (a backslash outside COPY data), so a dump cannot run shell commands.
# Allowed: \restrict / \unrestrict, which newer pg_dump versions emit.
incopy {
    print
    if ($0 == "\\.") incopy = 0
    next
}
/\\/ {
    if ($0 ~ /^\\(restrict|unrestrict) [A-Za-z0-9]+$/) { print; next }
    printf "BLOCKED: backslash outside COPY data at line %d: %s\n", NR, substr($0, 1, 120) > "/dev/stderr"
    exit 3
}
/^COPY .* FROM stdin;$/ { incopy = 1 }
{ print }
