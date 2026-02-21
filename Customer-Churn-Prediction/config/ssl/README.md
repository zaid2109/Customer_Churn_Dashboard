# SSL certificates

`docker-compose.yml` mounts this folder into the Nginx container at `/etc/nginx/ssl`.

Provide:

- `cert.pem`
- `key.pem`

For local development you can use a self-signed certificate; for production use a valid certificate issued by your CA.

