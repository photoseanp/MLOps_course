{{- define "mlops.fullname" -}}
{{- printf "%s-serve" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- define "mlops.selector" -}}
app.kubernetes.io/name: mlops-serve
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
