import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './FormattedAnswer.css';

interface FormattedAnswerProps {
  data: any;
}

const FormattedAnswer: React.FC<FormattedAnswerProps> = ({ data }) => {
  const { answer, previous_cases } = data;

  return (
    <div className="formatted-answer">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{answer}</ReactMarkdown>
      {previous_cases && previous_cases.length > 0 && (
        <div className="previous-cases">
          <h3 className="cases-title">Relevant Case Law</h3>
          <ul>
            {previous_cases.map((caseItem: any, index: number) => (
              <li key={index} className="case-item">
                <h4 className="case-title">{caseItem.case_name}</h4>
                <p className="case-citation">{caseItem.citation}</p>
                <p className="case-summary">{caseItem.summary}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};

export default FormattedAnswer;
