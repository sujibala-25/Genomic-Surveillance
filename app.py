# app.py
# Genomics Surveillance System - Improved User Interface
from flask import Flask
import dash
from dash import dcc, html, Input, Output, State, dash_table, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from genomics_analysis import GenomicsSurveillanceSystem
import traceback

# Initialize Flask server
server = Flask(__name__)

# Initialize Dash app with a modern theme
app = dash.Dash(__name__, server=server, external_stylesheets=[dbc.themes.FLATLY])

# Define the layout of the app with better spacing
app.layout = dbc.Container([
    # Store components for analysis results
    dcc.Store(id='covid-results', data={}),
    dcc.Store(id='bacteria-results', data={}),
    dcc.Store(id='user-results', data={}),
    dcc.Store(id='user-input-data', data={}),
    
    # Header with gradient background and more padding
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H1("🧬 Personalized Genomics Surveillance", 
                       className="display-5 display-md-4 text-center mb-3"),
                html.P("Upload your genomic data for personalized pathogen analysis", 
                       className="lead text-center mb-0"),
            ], style={
                'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
                'color': 'white',
                'padding': '3rem 1rem',
                'borderRadius': '15px',
                'boxShadow': '0 4px 6px rgba(0, 0, 0, 0.1)'
            })
        ], width=12)
    ], className="mb-5"),
    
    # Control Panel with better spacing
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H4("Analysis Options", className="mb-0"),
                    html.Span("Choose your analysis type", className="text-muted")
                ]),
                dbc.CardBody([
                    dbc.Tabs([
                        dbc.Tab(label="🔬 User Input", tab_id="user-input-tab"),
                        dbc.Tab(label="🦠 SARS-CoV-2", tab_id="covid-tab"),
                        dbc.Tab(label="🦠 Bacteria", tab_id="bacteria-tab"),
                    ], id="analysis-tabs", active_tab="user-input-tab"),
                    
                    # User Input Form (initially visible)
                    html.Div(id="user-input-form", children=[
                        html.Hr(),
                        html.H5("🧬 Enter Your Genomic Data", className="mb-4"),
                        
                        # Pathogen Type Selection
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Pathogen Type", className="mt-2"),
                                dcc.Dropdown(
                                    id='user-pathogen-type',
                                    options=[
                                        {'label': 'SARS-CoV-2', 'value': 'sars-cov-2'},
                                        {'label': 'Antibiotic-Resistant Bacteria', 'value': 'antibiotic-resistant-bacteria'}
                                    ],
                                    value='sars-cov-2',
                                    clearable=False,
                                    className="mb-3"
                                )
                            ], width=12)
                        ], className="mb-3"),
                        
                        # Sample Information
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Sample ID", className="mt-2"),
                                dbc.Input(
                                    id='user-sample-id',
                                    type='text',
                                    placeholder='Enter sample identifier',
                                    value='USER_001',
                                    className="mb-3"
                                )
                            ], width=6),
                            dbc.Col([
                                dbc.Label("Collection Date", className="mt-2"),
                                dcc.DatePickerSingle(
                                    id='user-collection-date',
                                    date=pd.to_datetime('today').date(),
                                    max_date_allowed=pd.to_datetime('today').date(),
                                    className="mb-3"
                                )
                            ], width=6)
                        ], className="mb-3"),
                        
                        # SARS-CoV-2 Specific Fields
                        html.Div(id='covid-fields', children=[
                            html.H6("SARS-CoV-2 Specific Parameters", className="mt-4 mb-3 text-primary"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Spike Protein Mutations"),
                                    dbc.Input(
                                        id='user-spike-mutations',
                                        type='number',
                                        min=0,
                                        max=100,
                                        value=15,
                                        step=1,
                                        className="mb-3"
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Nucleocapsid Mutations"),
                                    dbc.Input(
                                        id='user-nucleocapsid-mutations',
                                        type='number',
                                        min=0,
                                        max=50,
                                        value=8,
                                        step=1,
                                        className="mb-3"
                                    )
                                ], width=6)
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("GC Content (%)"),
                                    dbc.Input(
                                        id='user-gc-content',
                                        type='number',
                                        min=0,
                                        max=100,
                                        value=38,
                                        step=0.1,
                                        className="mb-3"
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Sequence Quality"),
                                    dbc.Input(
                                        id='user-quality-score',
                                        type='number',
                                        min=0,
                                        max=1,
                                        value=0.9,
                                        step=0.01,
                                        className="mb-3"
                                    )
                                ], width=6)
                            ], className="mb-3")
                        ]),
                        
                        # Bacteria Specific Fields (initially hidden)
                        html.Div(id='bacteria-fields', children=[
                            html.H6("Bacteria Specific Parameters", className="mt-4 mb-3 text-success"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Resistance Genes Count"),
                                    dbc.Input(
                                        id='user-resistance-genes',
                                        type='number',
                                        min=0,
                                        max=50,
                                        value=10,
                                        step=1,
                                        className="mb-3"
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Mutation Count"),
                                    dbc.Input(
                                        id='user-mutation-count',
                                        type='number',
                                        min=0,
                                        max=200,
                                        value=50,
                                        step=1,
                                        className="mb-3"
                                    )
                                ], width=6)
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Plasmid Count"),
                                    dbc.Input(
                                        id='user-plasmid-count',
                                        type='number',
                                        min=0,
                                        max=20,
                                        value=2,
                                        step=1,
                                        className="mb-3"
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("MIC Value (μg/mL)"),
                                    dbc.Input(
                                        id='user-mic-value',
                                        type='number',
                                        min=0.1,
                                        max=512,
                                        value=16,
                                        step=0.1,
                                        className="mb-3"
                                    )
                                ], width=6)
                            ], className="mb-3"),
                            
                            # Antibiotic Resistance Checkboxes
                            html.H6("Antibiotic Resistance Profile", className="mt-3 mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Checklist(
                                        id='user-antibiotic-resistance',
                                        options=[
                                            {'label': 'Penicillin', 'value': 'penicillin'},
                                            {'label': 'Cephalosporin', 'value': 'cephalosporin'},
                                            {'label': 'Carbapenem', 'value': 'carbapenem'},
                                            {'label': 'Fluoroquinolone', 'value': 'fluoroquinolone'},
                                            {'label': 'Aminoglycoside', 'value': 'aminoglycoside'}
                                        ],
                                        value=['penicillin', 'cephalosporin'],
                                        inline=False,
                                        className="mb-3"
                                    )
                                ], width=12)
                            ])
                        ], style={'display': 'none'}),
                        
                        # Submit Button
                        dbc.Row([
                            dbc.Col([
                                dbc.Button(
                                    [html.I(className="fas fa-microscope mr-2"), "Analyze My Sample"],
                                    id="analyze-user-button",
                                    color="primary",
                                    size="lg",
                                    className="w-100 mt-4",
                                    style={'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)'}
                                )
                            ], width=12)
                        ], className="mt-3")
                    ]),
                    
                    # System Analysis Buttons (hidden by default)
                    html.Div(id="system-analysis-buttons", style={'display': 'none'}, children=[
                        html.Hr(),
                        html.H5("System Dataset Analysis", className="mb-3"),
                        dbc.Row([
                            dbc.Col([
                                dbc.Button(
                                    [html.I(className="fas fa-virus mr-2"), "Analyze COVID-19 Dataset"],
                                    id="run-covid-button",
                                    color="primary",
                                    size="md",
                                    className="w-100 mb-3"
                                )
                            ], width=6),
                            dbc.Col([
                                dbc.Button(
                                    [html.I(className="fas fa-bacterium mr-2"), "Analyze Bacteria Dataset"],
                                    id="run-bacteria-button",
                                    color="success",
                                    size="md",
                                    className="w-100 mb-3"
                                )
                            ], width=6),
                        ]),
                        dbc.Row([
                            dbc.Col([
                                dbc.Button(
                                    [html.I(className="fas fa-sync-alt mr-2"), "Run Both Analyses"],
                                    id="run-both-button",
                                    color="info",
                                    size="lg",
                                    className="w-100",
                                    style={'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)'}
                                )
                            ], width=12)
                        ])
                    ])
                ])
            ], className="shadow-sm")
        ], width=12, md=4),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H4("Analysis Status", className="mb-0"),
                    html.Span("Real-time progress updates", className="text-muted")
                ]),
                dbc.CardBody([
                    html.Div(id="analysis-status-container", children=[
                        html.Div([
                            html.H6("User Analysis", className="text-primary mb-4"),
                            html.Div(id="user-status", children=[
                                html.Div([
                                    html.I(className="fas fa-user-circle fa-3x mb-3 text-primary"),
                                    html.H5("Ready to Analyze Your Sample", className="text-center"),
                                    html.P("Enter your data and click 'Analyze My Sample'", className="text-center text-muted")
                                ], className="text-center p-4 border rounded bg-light")
                            ])
                        ]),
                        html.Div([
                            html.H6("System Analysis", className="text-muted mb-4 mt-5"),
                            html.Div(id="system-status", children=[
                                html.Div([
                                    html.I(className="fas fa-database fa-3x mb-3 text-muted"),
                                    html.H5("System Datasets Not Analyzed", className="text-center"),
                                    html.P("Click on system analysis buttons to start", className="text-center text-muted")
                                ], className="text-center p-4 border rounded bg-light")
                            ])
                        ])
                    ])
                ])
            ], className="shadow-sm")
        ], width=12, md=8)
    ], className="mb-5"),
    
    # Results Section with Tabs
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    dbc.Tabs([
                        dbc.Tab(label="📊 Dashboard", tab_id="dashboard-tab"),
                        dbc.Tab(label="📋 Report", tab_id="report-tab"),
                        dbc.Tab(label="📈 Data", tab_id="data-tab"),
                    ], id="results-tabs", active_tab="dashboard-tab")
                ]),
                dbc.CardBody([
                    html.Div(id="results-content", className="p-0")
                ])
            ], className="shadow-sm")
        ], width=12)
    ])
], fluid=True, className="p-4")

# Callback to toggle form fields based on pathogen type
@app.callback(
    [Output("covid-fields", "style"),
     Output("bacteria-fields", "style")],
    [Input("user-pathogen-type", "value")]
)
def toggle_form_fields(pathogen_type):
    if pathogen_type == 'sars-cov-2':
        return {}, {'display': 'none'}
    else:
        return {'display': 'none'}, {}

# Callback to toggle between user input and system analysis
@app.callback(
    [Output("user-input-form", "style"),
     Output("system-analysis-buttons", "style")],
    [Input("analysis-tabs", "active_tab")]
)
def toggle_analysis_mode(active_tab):
    if active_tab == 'user-input-tab':
        return {}, {'display': 'none'}
    else:
        return {'display': 'none'}, {}

# Callback for updating results content
@app.callback(
    Output("results-content", "children"),
    [Input("results-tabs", "active_tab")],
    [State("user-results", "data"),
     State("covid-results", "data"),
     State("bacteria-results", "data")]
)
def render_results_content(active_tab, user_results, covid_results, bacteria_results):
    if active_tab == "dashboard-tab":
        return html.Div([
            # User Dashboard (if available)
            html.Div(id="user-dashboard-section", children=[
                html.H5("👤 Your Sample Analysis", className="text-primary mb-4"),
                dcc.Loading(
                    id="loading-user-dashboard",
                    children=[
                        dcc.Graph(
                            id="user-dashboard", 
                            figure=user_results.get('dashboard', go.Figure()),
                            config={'displayModeBar': True, 'displaylogo': False},
                            style={'height': '500px'}
                        )
                    ],
                    type="circle"
                )
            ] if user_results else None),
            
            # System Dashboards (if available)
            html.Div(id="system-dashboard-section", children=[
                html.Hr(),
                html.H5("🔬 System Dataset Analysis", className="text-muted mb-4"),
                dbc.Row([
                    dbc.Col([
                        html.H6("🦠 SARS-CoV-2", className="text-primary mb-3"),
                        dcc.Loading(
                            id="loading-covid-dashboard",
                            children=[
                                dcc.Graph(
                                    id="covid-dashboard", 
                                    figure=covid_results.get('dashboard', go.Figure()),
                                    config={'displayModeBar': True, 'displaylogo': False},
                                    style={'height': '400px'}
                                )
                            ],
                            type="circle"
                        )
                    ], width=12, md=6),
                    dbc.Col([
                        html.H6("🦠 Bacteria", className="success mb-3"),
                        dcc.Loading(
                            id="loading-bacteria-dashboard",
                            children=[
                                dcc.Graph(
                                    id="bacteria-dashboard", 
                                    figure=bacteria_results.get('dashboard', go.Figure()),
                                    config={'displayModeBar': True, 'displaylogo': False},
                                    style={'height': '400px'}
                                )
                            ],
                            type="circle"
                        )
                    ], width=12, md=6)
                ])
            ] if covid_results or bacteria_results else None)
        ])
    
    elif active_tab == "report-tab":
        return html.Div([
            # User Report (if available)
            html.Div(id="user-report-section", children=[
                html.H5("👤 Your Sample Report", className="text-primary mb-4"),
                html.Div(user_results.get('report_html', [
                    html.P("No user analysis results available", className="text-muted")
                ]))
            ] if user_results else None),
            
            # System Reports (if available)
            html.Div(id="system-report-section", children=[
                html.Hr(),
                html.H5("🔬 System Dataset Reports", className="text-muted mb-4"),
                dbc.Row([
                    dbc.Col([
                        html.H6("🦠 SARS-CoV-2", className="text-primary mb-3"),
                        html.Div(covid_results.get('report_html', [
                            html.P("No COVID-19 analysis results available", className="text-muted")
                        ]))
                    ], width=12, md=6),
                    dbc.Col([
                        html.H6("🦠 Bacteria", className="success mb-3"),
                        html.Div(bacteria_results.get('report_html', [
                            html.P("No bacteria analysis results available", className="text-muted")
                        ]))
                    ], width=12, md=6)
                ])
            ] if covid_results or bacteria_results else None)
        ])
    
    elif active_tab == "data-tab":
        return html.Div([
            # User Data (if available)
            html.Div(id="user-data-section", children=[
                html.H5("👤 Your Sample Data", className="text-primary mb-4"),
                html.Div(user_results.get('data_sample', [
                    html.P("No user data available", className="text-muted")
                ]))
            ] if user_results else None),
            
            # System Data (if available)
            html.Div(id="system-data-section", children=[
                html.Hr(),
                html.H5("🔬 System Dataset Samples", className="text-muted mb-4"),
                dbc.Row([
                    dbc.Col([
                        html.H6("🦠 SARS-CoV-2", className="text-primary mb-3"),
                        html.Div(covid_results.get('data_sample', [
                            html.P("No COVID-19 data available", className="text-muted")
                        ]))
                    ], width=12, md=6),
                    dbc.Col([
                        html.H6("🦠 Bacteria", className="success mb-3"),
                        html.Div(bacteria_results.get('data_sample', [
                            html.P("No bacteria data available", className="text-muted")
                        ]))
                    ], width=12, md=6)
                ])
            ] if covid_results or bacteria_results else None)
        ])

# Function to generate system report HTML
def generate_system_report_html(gss, pathogen_type, report_data):
    try:
        report_html = []
        
        # Header
        report_html.append(html.H4(f"🔬 {pathogen_type.replace('-', ' ').title()} System Analysis Report"))
        
        # Key metrics
        report = report_data['report']
        report_html.append(html.H5("📊 Key Metrics"))
        
        metrics_row = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"{report['total_sequences']:,}", className="text-primary mb-0"),
                        html.P("Total Sequences", className="text-muted mb-0 small")
                    ])
                ], className="text-center mb-3")
            ], width=6, md=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"{report['variants_detected']}", className="info mb-0"),
                        html.P("Variants Detected", className="text-muted mb-0 small")
                    ])
                ], className="text-center mb-3")
            ], width=6, md=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"{report['avg_risk_score']:.3f}", className="warning mb-0"),
                        html.P("Avg Risk Score", className="text-muted mb-0 small")
                    ])
                ], className="text-center mb-3")
            ], width=6, md=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"{report['high_risk_sequences']:,}", className="danger mb-0"),
                        html.P("High-Risk Sequences", className="text-muted mb-0 small")
                    ])
                ], className="text-center mb-3")
            ], width=6, md=3),
        ])
        report_html.append(metrics_row)
        
        # Variant summary
        variant_summary = report_data['variant_summary']
        report_html.append(html.H5("🧬 Variant Summary"))
        
        variant_table = html.Table([
            html.Thead([
                html.Tr([
                    html.Th("Variant"),
                    html.Th("Sequences"),
                    html.Th("Risk Score"),
                    html.Th("Avg Mutations")
                ], className="table-dark")
            ]),
            html.Tbody([
                html.Tr([
                    html.Td(html.Strong(variant)),
                    html.Td(f"{data['sequence_id']:,}"),
                    html.Td([
                        html.Span(f"{data['risk_score']:.3f}", 
                                className=f"badge {'bg-danger' if data['risk_score'] > 0.7 else 'bg-warning' if data['risk_score'] > 0.4 else 'bg-success'}")
                    ]),
                    html.Td(f"{data.iloc[2]:.1f}")
                ]) for variant, data in variant_summary.iterrows()
            ])
        ], className="table table-striped table-hover")
        
        report_html.append(variant_table)
        
        # Additional info for bacteria
        if pathogen_type == 'antibiotic-resistant-bacteria' and report_data.get('resistance_summary'):
            resistance_summary = report_data['resistance_summary']
            
            # Antibiotic resistance rates
            report_html.append(html.H5("💊 Antibiotic Resistance Rates"))
            
            resistance_table = html.Table([
                html.Thead([
                    html.Tr([
                        html.Th("Antibiotic"),
                        html.Th("Resistance Rate"),
                        html.Th("Status")
                    ], className="table-dark")
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(html.Strong(ab.replace('_', ' ').title())),
                        html.Td(f"{rate:.1f}%"),
                        html.Td([
                            html.Span("High Risk", className="badge bg-danger") if rate > 70 else
                            html.Span("Medium Risk", className="badge bg-warning") if rate > 40 else
                            html.Span("Low Risk", className="badge bg-success")
                        ])
                    ]) for ab, rate in resistance_summary['resistance_rates'].items()
                ])
            ], className="table table-striped table-hover")
            
            report_html.append(resistance_table)
            
            # Gene prevalence
            report_html.append(html.H5("🧪 Resistance Gene Prevalence"))
            
            gene_table = html.Table([
                html.Thead([
                    html.Tr([
                        html.Th("Gene"),
                        html.Th("Prevalence"),
                        html.Th("Status")
                    ], className="table-dark")
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(html.Strong(gene)),
                        html.Td(f"{prevalence:.1f}%"),
                        html.Td([
                            html.Span("Widespread", className="badge bg-danger") if prevalence > 50 else
                            html.Span("Common", className="badge bg-warning") if prevalence > 20 else
                            html.Span("Rare", className="badge bg-info")
                        ])
                    ]) for gene, prevalence in resistance_summary['gene_prevalence'].items()
                ])
            ], className="table table-striped table-hover")
            
            report_html.append(gene_table)
        
        # Emerging variants
        emerging = report_data['emerging_variants']
        if len(emerging) > 0:
            report_html.append(html.H5("⚠️ Emerging Variants Alert", className="text-danger"))
            report_html.append(dbc.Alert([
                html.H4("Potential Emerging Variants Detected", className="alert-heading"),
                html.P(f"Found {len(emerging)} sequences with unusual characteristics that may indicate emerging variants."),
                html.P("These sequences should be prioritized for further investigation.", className="mb-0")
            ], color="danger"))
            
            emerging_table = html.Table([
                html.Thead([
                    html.Tr([
                        html.Th("Sequence ID"),
                        html.Th("Variant"),
                        html.Th("Risk Score")
                    ], className="table-dark")
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(html.Code(row['sequence_id'])),
                        html.Td(html.Strong(row[gss.features['variant_col']])),
                        html.Td([
                            html.Span(f"{row['risk_score']:.3f}", 
                                    className=f"badge {'bg-danger' if row['risk_score'] > 0.7 else 'bg-warning'}")
                        ])
                    ]) for _, row in emerging.head(5).iterrows()
                ])
            ], className="table table-striped table-hover table-danger")
            
            report_html.append(emerging_table)
        
        return report_html
    except Exception as e:
        return [html.P(f"Error generating report: {str(e)}")]

# Callback to analyze user input
@app.callback(
    [Output("user-status", "children"),
     Output("user-results", "data"),
     Output("user-input-data", "data")],
    [Input("analyze-user-button", "n_clicks")],
    [State("user-pathogen-type", "value"),
     State("user-sample-id", "value"),
     State("user-collection-date", "date"),
     State("user-spike-mutations", "value"),
     State("user-nucleocapsid-mutations", "value"),
     State("user-gc-content", "value"),
     State("user-quality-score", "value"),
     State("user-resistance-genes", "value"),
     State("user-mutation-count", "value"),
     State("user-plasmid-count", "value"),
     State("user-mic-value", "value"),
     State("user-antibiotic-resistance", "value")],
    prevent_initial_call=True
)
def analyze_user_input(n_clicks, pathogen_type, sample_id, collection_date, 
                      spike_mutations, nucleocapsid_mutations, gc_content, quality_score,
                      resistance_genes, mutation_count, plasmid_count, mic_value, antibiotic_resistance):
    if n_clicks is None:
        return {}, {}, {}
    
    try:
        # Show loading status
        status = html.Div([
            html.Div([
                html.Div(className="spinner-border text-primary", role="status"),
                html.Span(className="sr-only", children="Loading..."),
            ], className="text-center mb-3"),
            html.H5("Analyzing Your Sample...", className="text-center"),
            html.P("Processing your genomic data", className="text-center text-muted")
        ], className="text-center p-4 border border-primary rounded bg-light")
        
        # Validate inputs
        if not sample_id:
            raise ValueError("Sample ID is required")
        
        if not collection_date:
            raise ValueError("Collection date is required")
        
        # Create user data based on pathogen type
        if pathogen_type == 'sars-cov-2':
            user_data = {
                'sequence_id': [sample_id],
                'collection_date': [collection_date],
                'country': ['User Sample'],
                'spike_mutations': [spike_mutations],
                'nucleocapsid_mutations': [nucleocapsid_mutations],
                'envelope_mutations': [int(spike_mutations * 0.3)],
                'membrane_mutations': [int(spike_mutations * 0.4)],
                'gc_content': [gc_content],
                'sequence_length': [29903],
                'quality_score': [quality_score],
            }
            
            # Determine variant based on spike mutations
            if spike_mutations > 30:
                variant = 'Omicron'
                risk = 0.85
            elif spike_mutations > 20:
                variant = 'Delta'
                risk = 0.75
            elif spike_mutations > 10:
                variant = 'Alpha'
                risk = 0.65
            else:
                variant = 'Original'
                risk = 0.35
            
            user_data['variant'] = [variant]
            user_data['risk_score'] = [risk]
            user_data['transmissibility'] = [risk * 0.9]
            user_data['severity'] = [risk * 0.8]
            user_data['immune_escape'] = [risk * 0.7]
            
        else:  # antibiotic-resistant-bacteria
            user_data = {
                'sequence_id': [sample_id],
                'collection_date': [collection_date],
                'country': ['User Sample'],
                'resistance_genes_count': [resistance_genes],
                'mutation_count': [mutation_count],
                'plasmid_count': [plasmid_count],
                'quality_score': [quality_score],
            }
            
            # Determine resistance type based on resistance genes
            if resistance_genes > 15:
                res_type = 'XDR'
                risk = 0.9
            elif resistance_genes > 10:
                res_type = 'MDR'
                risk = 0.75
            elif resistance_genes > 5:
                res_type = 'ESBL'
                risk = 0.6
            elif resistance_genes > 2:
                res_type = 'MRSA'
                risk = 0.45
            else:
                res_type = 'Sensitive'
                risk = 0.25
            
            user_data['resistance_type'] = [res_type]
            user_data['risk_score'] = [risk]
            user_data['mic_value'] = [mic_value]
            user_data['transmissibility'] = [risk * 0.7]
            
            # Add antibiotic resistance based on selection
            antibiotics = ['penicillin', 'cephalosporin', 'carbapenem', 'fluoroquinolone', 'aminoglycoside']
            for ab in antibiotics:
                user_data[f'{ab}_resistance'] = [1 if ab in antibiotic_resistance else 0]
            
            # Add resistance genes based on selection
            resistance_genes_map = {
                'penicillin': 'mecA',
                'cephalosporin': 'blaCTX-M',
                'carbapenem': 'KPC',
                'fluoroquinolone': 'NDM-1',
                'aminoglycoside': 'VIM'
            }
            for ab, gene in resistance_genes_map.items():
                user_data[f'{gene}_gene'] = [1 if ab in antibiotic_resistance else 0]
        
        # Create DataFrame
        user_df = pd.DataFrame(user_data)
        
        # Create surveillance system for analysis
        gss = GenomicsSurveillanceSystem(pathogen_type=pathogen_type)
        gss.data = user_df
        
        # Preprocess data
        gss.preprocess_data()
        
        # Perform variant clustering only if enough samples
        if len(gss.data) >= 6:
            gss.perform_variant_clustering()
        
        # Train models only if enough samples
        if len(gss.data) >= 2:
            gss.train_variant_classifier()
            gss.train_risk_predictor()
            if pathogen_type == 'antibiotic-resistant-bacteria':
                gss.train_resistance_predictor()
        
        # Detect anomalies
        gss.detect_anomalies()
        
        # Generate report
        report_data = gss.generate_surveillance_report()
        
        # Create dashboard
        dashboard_fig = gss.create_surveillance_dashboard()
        
        # Create personalized report HTML
        report_html = []
        
        # Personalized header
        report_html.append(html.Div([
            html.H4(f"👤 Personalized Report for Sample: {sample_id}"),
            html.P(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}", className="text-muted"),
        ], className="mb-4"))
        
        # Key findings
        report_html.append(html.H5("🔍 Key Findings"))
        
        if pathogen_type == 'sars-cov-2':
            findings = [
                f"Variant Identified: {variant}",
                f"Risk Score: {risk:.2f} ({'High' if risk > 0.7 else 'Medium' if risk > 0.4 else 'Low'} Risk)",
                f"Spike Protein Mutations: {spike_mutations}",
                f"Predicted Transmissibility: {risk * 0.9:.2f}",
                f"Predicted Severity: {risk * 0.8:.2f}",
                f"Immune Escape Potential: {risk * 0.7:.2f}"
            ]
        else:
            findings = [
                f"Resistance Type: {res_type}",
                f"Risk Score: {risk:.2f} ({'High' if risk > 0.7 else 'Medium' if risk > 0.4 else 'Low'} Risk)",
                f"Resistance Genes: {resistance_genes}",
                f"MIC Value: {mic_value} μg/mL",
                f"Plasmid Count: {plasmid_count}",
                f"Antibiotic Resistance Profile: {', '.join(antibiotic_resistance) if antibiotic_resistance else 'None detected'}"
            ]
        
        findings_list = [html.P(f"• {finding}") for finding in findings]
        report_html.extend(findings_list)
        
        # Recommendations
        report_html.append(html.H5("💡 Recommendations"))
        
        if pathogen_type == 'sars-cov-2':
            if risk > 0.7:
                recommendations = [
                    "High-risk variant detected - enhanced surveillance recommended",
                    "Consider booster vaccination if available",
                    "Monitor for symptoms closely",
                    "Follow public health guidelines strictly"
                ]
            elif risk > 0.4:
                recommendations = [
                    "Moderate-risk variant - standard precautions advised",
                    "Maintain current vaccination status",
                    "Practice good hygiene",
                    "Stay informed about local transmission rates"
                ]
            else:
                recommendations = [
                    "Low-risk variant - standard precautions sufficient",
                    "Maintain general health practices",
                    "No special interventions required"
                ]
        else:
            if risk > 0.7:
                recommendations = [
                    "Extensive drug resistance detected - urgent intervention needed",
                    "Consult infectious disease specialist immediately",
                    "May require combination antibiotic therapy",
                    "Infection control measures critical"
                ]
            elif risk > 0.4:
                recommendations = [
                    "Multi-drug resistance detected - careful treatment planning",
                    "Antibiotic susceptibility testing recommended",
                    "Consider alternative treatment options",
                    "Monitor treatment response closely"
                ]
            else:
                recommendations = [
                    "Limited resistance detected - standard treatment appropriate",
                    "First-line antibiotics likely effective",
                    "Standard infection control measures",
                    "Monitor for resistance development"
                ]
        
        recommendations_list = [html.P(f"• {rec}") for rec in recommendations]
        report_html.extend(recommendations_list)
        
        # Create data sample table
        data_sample = dash_table.DataTable(
            id='user-data-table',
            columns=[{"name": i, "id": i} for i in user_df.columns],
            data=user_df.to_dict('records'),
            page_size=10,
            style_table={'overflowX': 'auto'},
            style_cell={
                'height': 'auto',
                'minWidth': '100px', 'width': '100px', 'maxWidth': '180px',
                'whiteSpace': 'normal',
                'textAlign': 'left',
                'padding': '8px',
                'fontSize': '0.875rem'
            },
            style_header={
                'backgroundColor': 'rgb(30, 30, 30)',
                'color': 'white',
                'fontWeight': 'bold',
                'fontSize': '0.875rem'
            },
            style_data={
                'backgroundColor': 'rgb(248, 248, 248)',
                'color': 'black',
                'fontSize': '0.875rem'
            },
            style_data_conditional=[
                {
                    'if': {'row_index': 'odd'},
                    'backgroundColor': 'rgb(238, 238, 238)'
                }
            ]
        )
        
        # Success status
        status = html.Div([
            html.Div([
                html.I(className="fas fa-check-circle fa-3x mb-3 text-success"),
                html.H5("Analysis Complete!", className="text-center"),
                html.P(f"Successfully analyzed sample {sample_id}", className="text-center"),
                html.P(f"Pathogen: {pathogen_type.replace('-', ' ').title()}", className="text-center"),
            ], className="text-center p-4 border border-success rounded bg-success bg-opacity-10")
        ])
        
        # Store results
        user_results = {
            'dashboard': dashboard_fig,
            'report_html': report_html,
            'data_sample': data_sample
        }
        
        # Store input data
        input_data = {
            'pathogen_type': pathogen_type,
            'sample_id': sample_id,
            'collection_date': collection_date,
            'input_parameters': user_data
        }
        
        return status, user_results, input_data
    
    except Exception as e:
        # Error status with detailed error message
        error_message = str(e)
        if "report_html" in error_message:
            error_message = "Error generating report. Please try again with different input values."
        
        status = html.Div([
            html.Div([
                html.I(className="fas fa-exclamation-triangle fa-3x mb-3 text-danger"),
                html.H5("Analysis Failed", className="text-center"),
                html.P(f"Error: {error_message}", className="text-center"),
                html.P("Please check your input values and try again.", className="text-center mt-2"),
                dbc.Button("Try Again", id="retry-button", color="danger", className="mt-3")
            ], className="text-center p-4 border border-danger rounded bg-danger bg-opacity-10")
        ])
        return status, {}, {}

# Callback for system analysis
@app.callback(
    [Output("system-status", "children"),
     Output("covid-results", "data"),
     Output("bacteria-results", "data")],
    [Input("run-covid-button", "n_clicks"),
     Input("run-bacteria-button", "n_clicks"),
     Input("run-both-button", "n_clicks")],
    prevent_initial_call=True
)
def run_system_analysis(covid_clicks, bacteria_clicks, both_clicks):
    ctx = dash.callback_context
    if not ctx.triggered:
        return {}, {}, {}
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    # Show loading status
    status = html.Div([
        html.Div([
            html.Div(className="spinner-border text-info", role="status"),
            html.Span(className="sr-only", children="Loading..."),
        ], className="text-center mb-3"),
        html.H5("Analyzing System Datasets...", className="text-center"),
        html.P("Processing reference genomic data", className="text-center")
    ], className="text-center p-4 border border-info rounded bg-light")
    
    try:
        # Run analyses based on button clicked
        covid_results = {}
        bacteria_results = {}
        
        if button_id in ['run-covid-button', 'run-both-button']:
            gss = GenomicsSurveillanceSystem(pathogen_type='sars-cov-2')
            results = gss.run_full_analysis()
            report_html = generate_system_report_html(gss, 'sars-cov-2', results['report'])
            df = results.get('data', pd.DataFrame())
            if not df.empty:
                data_sample = dash_table.DataTable(
                    id='covid-data-table',
                    columns=[{"name": i, "id": i} for i in df.columns],
                    data=df.head(10).to_dict('records'),
                    page_size=10,
                    style_table={'overflowX': 'auto'},
                    style_cell={
                        'height': 'auto',
                        'minWidth': '100px', 'width': '100px', 'maxWidth': '180px',
                        'whiteSpace': 'normal',
                        'textAlign': 'left',
                        'padding': '8px',
                        'fontSize': '0.875rem'
                    },
                    style_header={
                        'backgroundColor': 'rgb(30, 30, 30)',
                        'color': 'white',
                        'fontWeight': 'bold',
                        'fontSize': '0.875rem'
                    },
                    style_data={
                        'backgroundColor': 'rgb(248, 248, 248)',
                        'color': 'black',
                        'fontSize': '0.875rem'
                    },
                    style_data_conditional=[
                        {
                            'if': {'row_index': 'odd'},
                            'backgroundColor': 'rgb(238, 238, 238)'
                        }
                    ]
                )
            else:
                data_sample = html.P("No data available", className="text-muted")
            covid_results = {
                'dashboard': results['dashboard'],
                'report_html': report_html,
                'data_sample': data_sample
            }
        
        if button_id in ['run-bacteria-button', 'run-both-button']:
            gss = GenomicsSurveillanceSystem(pathogen_type='antibiotic-resistant-bacteria')
            results = gss.run_full_analysis()
            report_html = generate_system_report_html(gss, 'antibiotic-resistant-bacteria', results['report'])
            df = results.get('data', pd.DataFrame())
            if not df.empty:
                data_sample = dash_table.DataTable(
                    id='bacteria-data-table',
                    columns=[{"name": i, "id": i} for i in df.columns],
                    data=df.head(10).to_dict('records'),
                    page_size=10,
                    style_table={'overflowX': 'auto'},
                    style_cell={
                        'height': 'auto',
                        'minWidth': '100px', 'width': '100px', 'maxWidth': '180px',
                        'whiteSpace': 'normal',
                        'textAlign': 'left',
                        'padding': '8px',
                        'fontSize': '0.875rem'
                    },
                    style_header={
                        'backgroundColor': 'rgb(30, 30, 30)',
                        'color': 'white',
                        'fontWeight': 'bold',
                        'fontSize': '0.875rem'
                    },
                    style_data={
                        'backgroundColor': 'rgb(248, 248, 248)',
                        'color': 'black',
                        'fontSize': '0.875rem'
                    },
                    style_data_conditional=[
                        {
                            'if': {'row_index': 'odd'},
                            'backgroundColor': 'rgb(238, 238, 238)'
                        }
                    ]
                )
            else:
                data_sample = html.P("No data available", className="text-muted")
            bacteria_results = {
                'dashboard': results['dashboard'],
                'report_html': report_html,
                'data_sample': data_sample
            }
        
        # Success status
        status = html.Div([
            html.Div([
                html.I(className="fas fa-check-circle fa-3x mb-3 text-success"),
                html.H5("System Analysis Complete!", className="text-center"),
                html.P("Reference datasets analyzed successfully", className="text-center"),
            ], className="text-center p-4 border border-success rounded bg-success bg-opacity-10")
        ])
        
        return status, covid_results, bacteria_results
    
    except Exception as e:
        # Error status with detailed error message
        error_message = str(e)
        if "report_html" in error_message:
            error_message = "Error generating system report. Please try again."
        
        status = html.Div([
            html.Div([
                html.I(className="fas fa-exclamation-triangle fa-3x mb-3 text-danger"),
                html.H5("System Analysis Failed", className="text-center"),
                html.P(f"Error: {error_message}", className="text-center"),
                html.P("Please try again or contact support.", className="text-center mt-2"),
                dbc.Button("Try Again", id="retry-system-button", color="danger", className="mt-3")
            ], className="text-center p-4 border border-danger rounded bg-danger bg-opacity-10")
        ])
        return status, {}, {}

# Run the app
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=True)

