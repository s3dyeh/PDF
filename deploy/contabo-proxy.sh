#!/bin/bash
# Run as root on the Contabo host after the PDF container is healthy.
set -euo pipefail
umask 077
script=$(realpath "$0")
app=/opt/s3dyeh-pdf
site=pdf.s3dyeh.com
frontend=/root/docker/frontend
shared=$frontend/nginx/default.conf
webroot=$frontend/certbot/www
base=$frontend/certbot/conf/s3dyeh-pdf
vhost=$base/site.conf
include='include /etc/letsencrypt/s3dyeh-pdf/site.conf;'
network=s3dyeh-pdf-private
cd "$app"
exec 9>"$app/proxy.lock"
flock -n 9 || { echo 'Another PDF setup is running'; exit 1; }

check_host() {
    test -f "$shared" && test -d "$webroot" || { echo 'Unexpected frontend layout'; exit 1; }
    for pair in "$shared:/etc/nginx/conf.d/default.conf" "$webroot:/var/www/certbot" "$frontend/certbot/conf:/etc/letsencrypt"; do
        docker inspect nginx --format '{{range .Mounts}}{{printf "%s:%s\n" .Source .Destination}}{{end}}' |
            grep -Fx "$pair" >/dev/null || { echo "Missing bind mount $pair"; exit 1; }
    done
    docker exec nginx cat /etc/nginx/conf.d/default.conf | cmp - "$shared"
    docker exec nginx nginx -t
    test "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q pdf)")" = healthy ||
        { echo 'PDF is not healthy yet'; exit 1; }
}

connect_proxy() {
    if ! docker network inspect "$network" -f '{{range .Containers}}{{println .Name}}{{end}}' | grep -Fx nginx >/dev/null; then
        docker network connect "$network" nginx
    fi
}

cert() {
    certbot "$@" --config-dir "$base/acme" --work-dir "$app/acme-work" --logs-dir "$app/acme-logs" --cert-name "$site"
}

install_renewal() {
    local unit=/etc/systemd/system/s3dyeh-pdf-renew
    for file in "$unit.service" "$unit.timer"; do
        if [[ -e "$file" ]] && ! grep -Fxq '# Managed by s3dyeh-pdf' "$file"; then
            echo "Existing unit $file needs review"
            exit 1
        fi
    done
    if [[ "$script" != "$app/proxy-maintenance.sh" ]]; then
        install -m 700 "$script" "$app/proxy-maintenance.sh"
    fi
    cat > "$unit.service" <<'SERVICE'
# Managed by s3dyeh-pdf
[Unit]
Description=Renew pdf.s3dyeh.com certificate
After=docker.service network-online.target
[Service]
Type=oneshot
ExecStart=/bin/bash /opt/s3dyeh-pdf/proxy-maintenance.sh renew
SERVICE
    cat > "$unit.timer" <<'TIMER'
# Managed by s3dyeh-pdf
[Unit]
Description=Check pdf.s3dyeh.com certificate twice daily
[Timer]
OnCalendar=*-*-* 03,15:00:00
RandomizedDelaySec=30m
Persistent=true
[Install]
WantedBy=timers.target
TIMER
    chmod 644 "$unit.service" "$unit.timer"
    systemctl daemon-reload
    systemctl enable --now s3dyeh-pdf-renew.timer
    systemctl is-active s3dyeh-pdf-renew.timer
}

write_site() {
    cat <<'HTTP'
server {
    listen 80;
    server_name pdf.s3dyeh.com;
    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        try_files $uri =404;
    }
    location / { return 308 https://pdf.s3dyeh.com$request_uri; }
}
server {
    listen 443 ssl;
    server_name pdf.s3dyeh.com;
HTTP
    if [[ "$1" == prepare ]]; then
        echo '    ssl_reject_handshake on;'
    else
        cat <<'TLS'
    ssl_certificate /etc/letsencrypt/s3dyeh-pdf/acme/live/pdf.s3dyeh.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/s3dyeh-pdf/acme/live/pdf.s3dyeh.com/privkey.pem;
    resolver 127.0.0.11 valid=15s ipv6=off;
    access_log off;
    client_max_body_size 128m;
    location / {
        set $pdf_backend s3dyeh-pdf-app:8765;
        proxy_pass http://$pdf_backend;
        proxy_http_version 1.1;
        proxy_set_header Host pdf.s3dyeh.com;
        proxy_set_header X-Forwarded-Proto https;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 900s;
        add_header Cache-Control "private, no-store" always;
        add_header X-Frame-Options DENY always;
        add_header X-Content-Type-Options nosniff always;
        add_header Referrer-Policy no-referrer always;
    }
TLS
    fi
    echo '}'
}

activate() {
    local mode=$1 backup first=0
    backup=$(mktemp -d "$app/nginx-backup.XXXXXXXX")
    cp "$shared" "$backup/default.conf"
    echo "Backup: $backup"
    if grep -Fxq "$include" "$shared"; then
        cp "$vhost" "$backup/site.conf"
    else
        if [[ "$mode" != prepare || -e "$vhost" ]] || docker exec nginx nginx -T 2>/dev/null | grep -F "$site" >/dev/null; then
            echo 'Unexpected existing configuration. Stopping.'
            exit 1
        fi
        first=1
    fi
    write_site "$mode" > "$base/site.new"
    cmp "$shared" "$backup/default.conf"
    mv "$base/site.new" "$vhost"
    if ((first)); then
        # The main config is a single-file bind mount. Preserve its inode.
        printf '\n%s\n' "$include" >> "$shared"
    fi
    if ! docker exec nginx nginx -t || ! docker exec nginx nginx -s reload; then
        if ((first)); then
            cat "$backup/default.conf" > "$shared"
            mv "$vhost" "$backup/failed.conf"
        else
            cp "$backup/site.conf" "$vhost"
        fi
        docker exec nginx nginx -t
        echo 'New configuration failed. Restored the previous files.'
        exit 1
    fi
}

case "$1" in
    prepare)
        check_host
        connect_proxy
        mkdir -p "$base"
        if ! grep -Fxq "$include" "$shared"; then activate prepare; fi
        sleep 2
        curl --noproxy '*' -fsS --resolve "$site:80:127.0.0.1" -o /dev/null -w '%{redirect_url}' "http://$site/" |
            grep -Fx "https://$site/"
        echo 'HTTP ready. Add DNS A record pdf -> 194.195.87.213'
        ;;
    enable)
        check_host
        grep -Fxq "$include" "$shared"
        connect_proxy
        python3 -c 'import socket,sys; a={x[4][0] for x in socket.getaddrinfo("pdf.s3dyeh.com",443)}; sys.exit(0 if a=={"194.195.87.213"} else "Unexpected DNS: "+str(a))'
        cert certonly --webroot -w "$webroot" -d "$site" --keep-until-expiring
        activate enable
        sleep 2
        test "$(curl --noproxy '*' --resolve "$site:443:127.0.0.1" -sS -o /dev/null -w '%{http_code}' "https://$site/")" = 401
        printf 'user = "pdf:%s"\n' "$(cat pdf.password)" |
            curl --noproxy '*' --resolve "$site:443:127.0.0.1" -fsS -K - "https://$site/health"
        echo
        echo 'HTTPS and authentication verified'
        install_renewal
        ;;
    renew)
        connect_proxy
        cert renew --quiet --deploy-hook 'docker exec nginx nginx -t && docker exec nginx nginx -s reload'
        ;;
    reconnect) connect_proxy ;;
    *) echo "Usage: bash $0 prepare|enable|renew|reconnect"; exit 2 ;;
esac
