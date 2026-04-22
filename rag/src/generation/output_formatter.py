"""
Output Formatter - Clean and structure analysis results
"""

import re
import json


class OutputFormatter:
    """Format analysis results for readable output"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Remove metadata prefix and clean text"""
        # Remove metadata prefix like "[Company: X | Year: Y | Section: Z]"
        text = re.sub(r'\[Company:.*?\]\s*', '', text)
        
        # Convert literal \n to actual newlines
        text = text.replace('\\n', '\n')
        
        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        
        # Remove partial sentences at the end
        sentences = text.split('. ')
        if len(sentences) > 1 and len(sentences[-1]) < 50:
            text = '. '.join(sentences[:-1]) + '.'
        
        return text.strip()
    
    @staticmethod
    def format_factual_lookup(result: dict) -> str:
        """Format factual lookup results"""
        output = []
        output.append("="*80)
        output.append(f"QUERY: {result['query']}")
        output.append("="*80)
        
        if 'value' in result:
            output.append(f"\n✓ {result['company']} - {result['metric']} ({result['year']})")
            output.append(f"  Value: {result['value']} {result.get('unit', '')}")
            output.append(f"  Source: {result.get('source', 'N/A')}")
        elif 'retrieved_chunks' in result:
            output.append(f"\nFound in {len(result['retrieved_chunks'])} locations:")
            for i, chunk in enumerate(result['retrieved_chunks'][:3], 1):
                clean = OutputFormatter.clean_text(chunk['text'])
                output.append(f"\n{i}. {chunk['section'].upper()} (Relevance: {chunk['relevance']:.2f})")
                output.append(f"   {clean[:300]}...")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_financial_analysis(result: dict) -> str:
        """Format financial analysis results"""
        output = []
        output.append("="*80)
        output.append(f"ANALYSIS: {result['query']}")
        output.append("="*80)
        
        if 'analysis' in result:
            output.append(f"\n{result['analysis']}")
            output.append(f"\nSources:")
            for src in result.get('sources', []):
                output.append(f"  - {src['section']} ({src['year']})")
        elif 'key_points' in result:
            output.append(f"\nKey Findings for {result['company']}:\n")
            for i, point in enumerate(result['key_points'], 1):
                clean = OutputFormatter.clean_text(point['excerpt'])
                output.append(f"{i}. {point['section'].upper()} ({point['year']})")
                output.append(f"   {clean}\n")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_peer_comparison(result: dict) -> str:
        """Format peer comparison results"""
        output = []
        output.append("="*80)
        output.append(f"COMPARISON: {result['query']}")
        output.append("="*80)
        
        for company, data in result.get('comparison_data', {}).items():
            output.append(f"\n{company.upper()}")
            output.append("-"*40)
            output.append(f"Sales: ₹{data.get('sales', 'N/A')} Cr")
            output.append(f"Net Profit: ₹{data.get('net_profit', 'N/A')} Cr")
            output.append(f"Market Cap: ₹{data.get('market_cap', 'N/A')} Cr")
            
            if 'narrative' in data:
                clean = OutputFormatter.clean_text(data['narrative'])
                output.append(f"\nHighlights: {clean[:200]}...")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_company_deep_dive(result: dict) -> str:
        """Format company deep dive results"""
        output = []
        output.append("="*80)
        output.append(f"DEEP DIVE: {result['company']}")
        output.append("="*80)
        
        # Financial trend
        if 'financial_trend' in result:
            output.append("\nFINANCIAL PERFORMANCE")
            output.append("-"*40)
            for year, data in result['financial_trend'].items():
                output.append(f"{year}: Sales ₹{data['sales']:.0f} Cr | Profit ₹{data['profit']:.0f} Cr")
        
        # Business model
        if 'business_model' in result:
            clean = OutputFormatter.clean_text(result['business_model'])
            output.append("\nBUSINESS MODEL")
            output.append("-"*40)
            output.append(clean[:400] + "...")
        
        # Growth drivers
        if 'growth_drivers' in result:
            clean = OutputFormatter.clean_text(result['growth_drivers'])
            output.append("\nGROWTH DRIVERS")
            output.append("-"*40)
            output.append(clean[:400] + "...")
        
        # Risks
        if 'key_risks' in result:
            clean = OutputFormatter.clean_text(result['key_risks'])
            output.append("\nKEY RISKS")
            output.append("-"*40)
            output.append(clean[:400] + "...")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_screening(result: dict) -> str:
        """Format screening results"""
        output = []
        output.append("="*80)
        output.append(f"SCREENING: {result['query']}")
        output.append("="*80)
        output.append(f"\nCriteria: {result.get('criteria', {})}")
        output.append(f"Matches: {len(result.get('matches', []))}\n")
        
        for match in result.get('matches', []):
            output.append(f"\n✓ {match['company']}")
            for metric, value in match.get('metrics', {}).items():
                output.append(f"  {metric}: {value}")
        
        if not result.get('matches'):
            output.append("\nNo companies match the criteria.")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_decision_making(result: dict) -> str:
        """Format decision making results"""
        output = []
        output.append("="*80)
        output.append(f"INVESTMENT PERSPECTIVE: {result['company']}")
        output.append("="*80)
        
        # Recent performance
        if 'recent_performance' in result:
            output.append("\nRECENT PERFORMANCE")
            output.append("-"*40)
            for year, data in result['recent_performance'].items():
                output.append(f"{year}: Sales ₹{data['sales']:.0f} Cr | Profit ₹{data['profit']:.0f} Cr")
        
        # Bull case
        if 'bull_case' in result:
            output.append("\nBULL CASE")
            output.append("-"*40)
            for i, point in enumerate(result['bull_case'][:3], 1):
                clean = OutputFormatter.clean_text(point)
                output.append(f"{i}. {clean[:250]}...")
        
        # Bear case
        if 'bear_case' in result:
            output.append("\nBEAR CASE")
            output.append("-"*40)
            for i, point in enumerate(result['bear_case'][:3], 1):
                clean = OutputFormatter.clean_text(point)
                output.append(f"{i}. {clean[:250]}...")
        
        return '\n'.join(output)
    
    @staticmethod
    def format_result(result: dict) -> str:
        """Route to appropriate formatter based on query type"""
        query_type = result.get('query_type', 'unknown')
        
        formatters = {
            'factual_lookup': OutputFormatter.format_factual_lookup,
            'financial_analysis_why': OutputFormatter.format_financial_analysis,
            'peer_comparison': OutputFormatter.format_peer_comparison,
            'company_deep_dive': OutputFormatter.format_company_deep_dive,
            'screening': OutputFormatter.format_screening,
            'decision_making': OutputFormatter.format_decision_making,
            'exploratory': OutputFormatter.format_financial_analysis  # Reuse
        }
        
        formatter = formatters.get(query_type, lambda x: json.dumps(x, indent=2))
        return formatter(result)